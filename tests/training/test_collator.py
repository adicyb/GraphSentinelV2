"""Unit and integration tests for TemporalBatchCollator and TemporalTrainingBatch.

Tests Phase 4.3 collator under Architectural Decision A10:
- Tensor-aligned batch creation with local node ID remapping.
- Single negative (K=1) and multiple negatives (K > 1).
- Error rejection on mismatched dimensions, timestamps, or missing seed IDs.
- Empty batch handling.
- Compatibility with HeteroGraphSAGE and HeteroGAT inductive encoders.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
)
from graphsentinel.graph.schema import (
    NODE_HOST,
    NODE_USER,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor
from graphsentinel.training.collator import (
    TemporalBatchCollator,
    TemporalTrainingBatch,
    extract_batch_node_embeddings,
)
from graphsentinel.training.negatives import TrainingNegativeGenerator


def _make_auth_event(
    time: int = 20,
    user: str = "U1@DOM1",
    src: str = "C100",
    dst: str = "C200",
) -> AuthEvent:
    return AuthEvent(time, user, user, src, dst, "Kerberos", "Network", "LogOn", "Success")


def _build_test_scenario(
    num_negatives: int = 1,
) -> tuple[list[TrainingAnchor], Any, CausalNeighborSubgraph]:
    """Helper creating aligned anchors, negative batch, and sampled subgraph."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    # Populate history at t=10
    tracker.stage_event(10.0, "U1@DOM1", "C100", "C200")
    tracker.stage_event(10.0, "U2@DOM1", "C100", "C300")
    tracker.stage_event(10.0, "U3@DOM1", "C200", "C400")
    tracker.stage_event(10.0, "U4@DOM1", "C200", "C500")
    tracker.stage_event(10.0, "U5@DOM1", "C200", "C600")
    tracker.commit_timestamp_batch(10.0)

    # Query events at t=20
    events = [
        _make_auth_event(20, "U1@DOM1", "C100", "C200"),
        _make_auth_event(20, "U2@DOM1", "C100", "C300"),
    ]
    anchors = extractor.extract_batch(events)

    generator = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=num_negatives,
        strategy=NegativeSamplingStrategy.UNIFORM,
        corruption_mode=CorruptionMode.DST_HOST,
        seed=42,
    )
    accepted_anchors, neg_batch = generator.generate_negatives(anchors, query_time=20.0)

    # Build snapshot and sample neighborhood around seed entities
    builder = HeteroGraphBuilder(tracker)
    snapshot = builder.build_as_of(20.0)

    pos_u = [a.user_id for a in accepted_anchors]
    pos_s = [a.src_host_id for a in accepted_anchors]
    pos_d = [a.dst_host_id for a in accepted_anchors]

    if num_negatives == 1:
        neg_u = neg_batch.neg_triples[:, 0].tolist()
        neg_s = neg_batch.neg_triples[:, 1].tolist()
        neg_d = neg_batch.neg_triples[:, 2].tolist()
    else:
        neg_u = neg_batch.neg_triples[..., 0].flatten().tolist()
        neg_s = neg_batch.neg_triples[..., 1].flatten().tolist()
        neg_d = neg_batch.neg_triples[..., 2].flatten().tolist()

    all_users = sorted(set(pos_u + neg_u))
    all_hosts = sorted(set(pos_s + pos_d + neg_s + neg_d))

    seed_nodes = {
        "user": torch.tensor(all_users, dtype=torch.long),
        "host": torch.tensor(all_hosts, dtype=torch.long),
    }

    sampler = HeteroNeighborSampler(fanout=[10, 5], seed=42)
    subgraph = sampler.sample_causal_neighborhood(
        full_graph=snapshot,
        seed_nodes=seed_nodes,
        query_time=20.0,
    )

    return accepted_anchors, neg_batch, subgraph


def test_collator_k1_single_negative() -> None:
    """Collate batch with K=1 single negative per anchor."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=1)
    collator = TemporalBatchCollator()

    batch = collator.collate(anchors, neg_batch, subgraph)

    assert isinstance(batch, TemporalTrainingBatch)
    assert batch.batch_size == 2
    assert batch.num_negatives == 1
    assert batch.pos_triples.shape == (2, 3)
    assert batch.neg_triples.shape == (2, 3)
    assert batch.pos_global_triples.shape == (2, 3)
    assert batch.neg_global_triples.shape == (2, 3)
    assert batch.query_time == 20.0

    # Local indices must be within subgraph node tensor bounds
    user_count = subgraph.subgraph_data[NODE_USER].x.size(0)
    host_count = subgraph.subgraph_data[NODE_HOST].x.size(0)

    assert (batch.pos_triples[:, 0] < user_count).all()
    assert (batch.pos_triples[:, 1] < host_count).all()
    assert (batch.pos_triples[:, 2] < host_count).all()

    assert (batch.neg_triples[:, 0] < user_count).all()
    assert (batch.neg_triples[:, 1] < host_count).all()
    assert (batch.neg_triples[:, 2] < host_count).all()


def test_collator_k3_multiple_negatives() -> None:
    """Collate batch with K=3 negatives per anchor produces (B, K, 3) negative tensor."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=3)
    collator = TemporalBatchCollator()

    batch = collator.collate(anchors, neg_batch, subgraph)

    assert batch.batch_size == 2
    assert batch.num_negatives == 3
    assert batch.pos_triples.shape == (2, 3)
    assert batch.neg_triples.shape == (2, 3, 3)
    assert batch.neg_global_triples.shape == (2, 3, 3)


def test_collator_rejection_on_dimension_mismatch() -> None:
    """Collator rejects dimension mismatch between anchors and negative batch."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=1)
    collator = TemporalBatchCollator()

    # Pass only 1 anchor instead of 2
    with pytest.raises(ValueError, match="Batch dimension mismatch"):
        collator.collate(anchors[:1], neg_batch, subgraph)


def test_collator_rejection_on_timestamp_mismatch() -> None:
    """Collator rejects mismatch between anchor query_time and subgraph query_time."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=1)
    collator = TemporalBatchCollator()

    # Tamper with anchor query time
    bad_anchor = TrainingAnchor(
        query_time=999.0,
        user=anchors[0].user,
        src_host=anchors[0].src_host,
        dst_host=anchors[0].dst_host,
        user_id=anchors[0].user_id,
        src_host_id=anchors[0].src_host_id,
        dst_host_id=anchors[0].dst_host_id,
        event_id="bad",
    )
    with pytest.raises(ValueError, match="Timestamp mismatch"):
        collator.collate([bad_anchor, anchors[1]], neg_batch, subgraph)


def test_collator_empty_batch_handling() -> None:
    """Empty batch produces B=0 batch with empty tensors."""
    _, neg_batch, subgraph = _build_test_scenario(num_negatives=1)
    collator = TemporalBatchCollator()

    # Create empty negative batch
    generator = TrainingNegativeGenerator(tracker=TemporalGraphTracker(), num_negatives=1)
    _, empty_neg_batch = generator.generate_negatives([], query_time=20.0)

    batch = collator.collate([], empty_neg_batch, subgraph)
    assert batch.batch_size == 0
    assert batch.pos_triples.shape == (0, 3)
    assert batch.neg_triples.shape == (0, 3)


def test_extract_node_embeddings_graphsage_and_gat() -> None:
    """extract_batch_node_embeddings computes tripartite embeddings for both GraphSAGE and GAT."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=2)
    collator = TemporalBatchCollator()
    batch = collator.collate(anchors, neg_batch, subgraph)

    # 1. HeteroGraphSAGE
    sage = HeteroGraphSAGE(hidden_dim=32, num_layers=2, dropout=0.0)
    pos_sage, neg_sage = extract_batch_node_embeddings(sage, batch)

    assert pos_sage[0].shape == (2, 32)
    assert pos_sage[1].shape == (2, 32)
    assert pos_sage[2].shape == (2, 32)

    assert neg_sage[0].shape == (2, 2, 32)
    assert neg_sage[1].shape == (2, 2, 32)
    assert neg_sage[2].shape == (2, 2, 32)

    # 2. HeteroGAT
    gat = HeteroGAT(hidden_dim=32, num_layers=2, heads=2, head_dim=16, dropout=0.0)
    pos_gat, neg_gat = extract_batch_node_embeddings(gat, batch)

    assert pos_gat[0].shape == (2, 32)
    assert pos_gat[1].shape == (2, 32)
    assert pos_gat[2].shape == (2, 32)

    assert neg_gat[0].shape == (2, 2, 32)
    assert neg_gat[1].shape == (2, 2, 32)
    assert neg_gat[2].shape == (2, 2, 32)


def test_batch_device_transfer() -> None:
    """batch.to('cpu') preserves all tensor shapes and metadata."""
    anchors, neg_batch, subgraph = _build_test_scenario(num_negatives=1)
    collator = TemporalBatchCollator()
    batch = collator.collate(anchors, neg_batch, subgraph)

    batch_cpu = batch.to("cpu")
    assert batch_cpu.batch_size == batch.batch_size
    assert torch.equal(batch_cpu.pos_triples, batch.pos_triples)
    assert torch.equal(batch_cpu.neg_triples, batch.neg_triples)
