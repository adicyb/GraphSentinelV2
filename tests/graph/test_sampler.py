"""Unit and integration tests for temporal heterogeneous neighbor sampler.

Validates Step 3.2.3 implementation against Technical Specification Revision 10,
Architectural Decision A10, and Section 8 test requirements:
1. test_strict_exclusion_of_edges_at_query_timestamp
2. test_exclusion_of_future_edges
3. test_exclusion_of_uncommitted_staged_edges
4. test_failed_transaction_edge_exclusion
5. test_same_timestamp_batch_consistency
6. test_no_source_graph_mutation
7. test_deterministic_sampling_identical_seeds
8. test_divergent_sampling_different_seeds
9. test_per_relation_fanout_enforcement
10. test_multi_hop_neighborhood_expansion
11. test_empty_neighborhood_handling
12. test_cold_start_entity_handling
13. test_reverse_edge_pair_consistency
14. test_edge_attribute_preservation
15. test_provenance_mismatch_rejection
16. test_snapshot_and_tracker_generation_mismatch
17. test_no_label_access
18. test_no_leakage_of_val_test_observations
19. test_duplicate_seed_capacity_deduplication
20. test_seed_node_overflow_strict_exception
21. test_paired_edge_consistency_and_slot_accounting
22. test_logical_edge_identity_and_reverse_discovery
23. test_r2_paired_edge_and_reverse_discovery
24. test_subgraph_truncation_observability
"""

from __future__ import annotations

import inspect
import time
import tracemalloc

import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph.builder import (
    HeteroGraphBuilder,
    SnapshotProvenanceContext,
)
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_ATTR_NAMES,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


@pytest.fixture
def populated_tracker() -> TemporalGraphTracker:
    """Fixture producing a tracker populated across multiple timestamp batches."""
    tracker = TemporalGraphTracker()
    # Batch 1 at t=100.0: U1 logs into C2 from C1; U2 logs into C3 from C1
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.stage_event(100.0, "U2", "C1", "C3")
    tracker.commit_timestamp_batch(100.0)

    # Batch 2 at t=200.0: U1 logs into C3 from C2
    tracker.stage_event(200.0, "U1", "C2", "C3")
    tracker.commit_timestamp_batch(200.0)
    return tracker


# 1. Strict exclusion of edges at query timestamp
def test_strict_exclusion_of_edges_at_query_timestamp(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Every sampled edge must strictly satisfy edge_timestamp < query_time (t' < t)."""
    # Stage an event at t=250.0 (query time)
    populated_tracker.stage_event(250.0, "U3", "C3", "C4")
    # Build graph snapshot as-of t=250.0 before committing batch 250.0
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u3_id = populated_tracker.indexer.lookup_user("U3")
    assert u3_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u3_id])},
        query_time=250.0,
    )

    # U3 only interacted at t=250.0. As-of t=250.0, strictly prior edges must have t < 250.0.
    # Therefore U3 should have zero historical incident edges in G_<250.
    for rel in ALL_RELATIONS:
        if rel in subgraph.subgraph_data.edge_types:
            assert subgraph.subgraph_data[rel].edge_index.size(1) == 0


# 2. Exclusion of future edges
def test_exclusion_of_future_edges(populated_tracker: TemporalGraphTracker) -> None:
    """Edges occurring at or after query_time must never be included in the sampled subgraph."""
    builder = HeteroGraphBuilder(populated_tracker)
    # Build graph as-of t=250.0 (contains t=100 and t=200, strictly excludes t=300)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=250.0,
    )

    # All edge attributes in sampled subgraph must have last_seen_time < 250.0
    for rel in ALL_RELATIONS:
        if rel in subgraph.subgraph_data.edge_types:
            attr = subgraph.subgraph_data[rel].edge_attr
            if attr.size(0) > 0:
                assert (attr[:, 2] < 250.0).all()
                assert (attr[:, 1] < 250.0).all()


# 3. Exclusion of uncommitted staged edges
def test_exclusion_of_uncommitted_staged_edges(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Staged events not yet committed must not be visible to the neighbor sampler."""
    # Stage a new uncommitted event at t=250.0
    populated_tracker.stage_event(250.0, "U1", "C1", "C99_STAGED")

    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=250.0,
    )

    # C99_STAGED was uncommitted and must not appear in the sampled subgraph
    c99_id = populated_tracker.indexer.lookup_host("C99_STAGED")
    if c99_id is not None:
        assert c99_id not in subgraph.subgraph_data[NODE_HOST].node_id.tolist()


# 4. Failed-transaction edge exclusion
def test_failed_transaction_edge_exclusion(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Edges rolled back from a failed commit transaction must be completely excluded."""
    # Stage event at t=250.0
    populated_tracker.stage_event(250.0, "U1", "C1", "C88_FAILED")
    with pytest.raises(ValueError, match="Commit timestamp mismatch"):
        # Commit at mismatched timestamp t=260.0 triggers commit rejection
        populated_tracker.commit_timestamp_batch(260.0)

    # Verify rollback
    assert populated_tracker._current_batch_time == 250.0
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=250.0,
    )

    c88_id = populated_tracker.indexer.lookup_host("C88_FAILED")
    if c88_id is not None:
        assert c88_id not in subgraph.subgraph_data[NODE_HOST].node_id.tolist()


# 5. Same-timestamp batch consistency
def test_same_timestamp_batch_consistency(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Events occurring at the same timestamp must observe the identical pre-update graph state."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)

    # Event 1 in batch: U1
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None
    subgraph_e1 = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=250.0,
    )

    # Event 2 in batch: U2
    u2_id = populated_tracker.indexer.lookup_user("U2")
    assert u2_id is not None
    subgraph_e2 = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u2_id])},
        query_time=250.0,
    )

    assert subgraph_e1.query_time == 250.0
    assert subgraph_e2.query_time == 250.0
    assert subgraph_e1.tracker_instance_id == subgraph_e2.tracker_instance_id
    assert subgraph_e1.committed_generation == subgraph_e2.committed_generation


# 6. No source graph mutation
def test_no_source_graph_mutation(populated_tracker: TemporalGraphTracker) -> None:
    """The source graph tensors must remain 100% bitwise identical before and after sampling."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    # Snapshot source tensors
    saved_node_feats = {
        ntype: bundle.graph[ntype].x.clone() for ntype in bundle.graph.node_types
    }
    saved_edge_indices = {
        rel: bundle.graph[rel].edge_index.clone() for rel in bundle.graph.edge_types
    }
    saved_edge_attrs = {
        rel: bundle.graph[rel].edge_attr.clone() for rel in bundle.graph.edge_types
    }

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    _ = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=250.0,
    )

    # Verify zero in-place mutation
    for ntype, feat in saved_node_feats.items():
        assert torch.equal(bundle.graph[ntype].x, feat)
    for rel, edge_idx in saved_edge_indices.items():
        assert torch.equal(bundle.graph[rel].edge_index, edge_idx)
    for rel, edge_at in saved_edge_attrs.items():
        assert torch.equal(bundle.graph[rel].edge_attr, edge_at)


# 7. Deterministic sampling with identical seeds
def test_deterministic_sampling_identical_seeds(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Two sampler instances initialized with identical seeds must yield identical subgraphs."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(300.0)

    sampler1 = HeteroNeighborSampler(fanout=[2, 2], seed=123)
    sampler2 = HeteroNeighborSampler(fanout=[2, 2], seed=123)

    u1_id = populated_tracker.indexer.lookup_user("U1")
    c1_id = populated_tracker.indexer.lookup_host("C1")
    assert u1_id is not None and c1_id is not None

    seeds = {
        NODE_USER: torch.tensor([u1_id]),
        NODE_HOST: torch.tensor([c1_id]),
    }

    subgraph1 = sampler1.sample_causal_neighborhood(bundle, seed_nodes=seeds)
    subgraph2 = sampler2.sample_causal_neighborhood(bundle, seed_nodes=seeds)

    for ntype in NODE_USER, NODE_HOST:
        assert torch.equal(
            subgraph1.subgraph_data[ntype].node_id,
            subgraph2.subgraph_data[ntype].node_id,
        )
        assert torch.equal(
            subgraph1.subgraph_data[ntype].x,
            subgraph2.subgraph_data[ntype].x,
        )
        assert torch.equal(
            subgraph1.seed_node_dict[ntype],
            subgraph2.seed_node_dict[ntype],
        )

    for rel in bundle.graph.edge_types:
        assert torch.equal(
            subgraph1.subgraph_data[rel].edge_index,
            subgraph2.subgraph_data[rel].edge_index,
        )
        assert torch.equal(
            subgraph1.subgraph_data[rel].edge_attr,
            subgraph2.subgraph_data[rel].edge_attr,
        )


# 8. Different seeds produce different samples when alternatives exist
def test_divergent_sampling_different_seeds() -> None:
    """When node degree > fanout, different random seeds can sample different neighbors."""
    tracker = TemporalGraphTracker()
    # User 1 connects to 20 different hosts at t=100.0
    for i in range(20):
        tracker.stage_event(100.0, "U1", "C_SRC", f"C_DST_{i}")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    u1_id = tracker.indexer.lookup_user("U1")
    assert u1_id is not None
    seeds = {NODE_USER: torch.tensor([u1_id])}

    sampler1 = HeteroNeighborSampler(fanout=[3], seed=42)
    sampler2 = HeteroNeighborSampler(fanout=[3], seed=999)

    subgraph1 = sampler1.sample_causal_neighborhood(bundle, seed_nodes=seeds)
    subgraph2 = sampler2.sample_causal_neighborhood(bundle, seed_nodes=seeds)

    # Both must sample exactly 3 edges along R1
    assert subgraph1.subgraph_data[REL_R1].edge_index.size(1) == 3
    assert subgraph2.subgraph_data[REL_R1].edge_index.size(1) == 3

    # Divergent sampled hosts between seed 42 and seed 999
    hosts1 = set(subgraph1.subgraph_data[NODE_HOST].node_id.tolist())
    hosts2 = set(subgraph2.subgraph_data[NODE_HOST].node_id.tolist())
    assert hosts1 != hosts2


# 9. Per-relation fanout enforcement
def test_per_relation_fanout_enforcement() -> None:
    """The number of sampled edges along each relation must not exceed fanout K."""
    tracker = TemporalGraphTracker()
    for i in range(15):
        tracker.stage_event(100.0, "U1", "C_SRC", f"C_DST_{i}")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    sampler = HeteroNeighborSampler(fanout=[5], seed=42)
    u1_id = tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
    )

    assert subgraph.subgraph_data[REL_R1].edge_index.size(1) <= 5


# 10. Multi-hop neighborhood expansion
def test_multi_hop_neighborhood_expansion(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Multi-hop sampling must expand from Hop 1 seeds into Hop 2 context."""
    # U1 -> C2 (hop 1); C2 -> C3 (hop 2)
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
    )

    c3_id = populated_tracker.indexer.lookup_host("C3")
    assert c3_id is not None
    # C3 reached via multi-hop expansion
    assert c3_id in subgraph.subgraph_data[NODE_HOST].node_id.tolist()


# 11. Empty neighborhood handling
def test_empty_neighborhood_handling() -> None:
    """Entities with no incident edges must be handled cleanly without error."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    # Empty seed nodes dict
    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.empty(0, dtype=torch.long)},
    )

    assert subgraph.batch_size == 0
    assert subgraph.subgraph_data[NODE_USER].node_id.numel() == 0
    assert subgraph.subgraph_data[REL_R1].edge_index.size(1) == 0


# 12. Cold-start entity handling
def test_cold_start_entity_handling(populated_tracker: TemporalGraphTracker) -> None:
    """Cold-start entity IDs unseen in snapshot history are assigned zero features."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    # 999 is cold-start entity
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([999])},
        query_time=250.0,
    )

    assert 999 in subgraph.subgraph_data[NODE_USER].node_id.tolist()
    local_idx = subgraph.seed_node_dict[NODE_USER][0].item()
    # Cold-start node feature must be zero-vector
    assert torch.equal(
        subgraph.subgraph_data[NODE_USER].x[local_idx],
        torch.zeros(NODE_FEATURE_DIM),
    )


# 13. Reverse-edge pair consistency
def test_reverse_edge_pair_consistency(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Forward and reverse edges must maintain exact pairwise consistency: |R_k| == |R_{k_rev}|."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(300.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    c1_id = populated_tracker.indexer.lookup_host("C1")
    assert u1_id is not None and c1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={
            NODE_USER: torch.tensor([u1_id]),
            NODE_HOST: torch.tensor([c1_id]),
        },
    )

    sg = subgraph.subgraph_data
    assert sg[REL_R1].edge_index.size(1) == sg[REL_R1_REV].edge_index.size(1)
    assert sg[REL_R2].edge_index.size(1) == sg[REL_R2_REV].edge_index.size(1)
    assert sg[REL_R3].edge_index.size(1) == sg[REL_R3_REV].edge_index.size(1)


# 14. Edge-attribute preservation
def test_edge_attribute_preservation(populated_tracker: TemporalGraphTracker) -> None:
    """Sampled edges must preserve all 4 causal dynamic edge attributes."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(300.0)

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    u1_id = populated_tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
    )

    r1_attr = subgraph.subgraph_data[REL_R1].edge_attr
    assert r1_attr.size(1) == EDGE_FEATURE_DIM
    assert len(EDGE_ATTR_NAMES) == 4
    # recurrence count >= 1
    assert (r1_attr[:, 0] >= 1.0).all()
    # first_seen_time <= last_seen_time
    assert (r1_attr[:, 1] <= r1_attr[:, 2]).all()


# 15. Provenance mismatch rejection
def test_provenance_mismatch_rejection(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Mismatched tracker instance ID or query timestamp must raise ValueError."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)

    # 1. Query time mismatch
    with pytest.raises(ValueError, match="must exactly match query_time"):
        sampler.sample_causal_neighborhood(
            bundle,
            seed_nodes={NODE_USER: torch.tensor([0])},
            query_time=200.0,  # Snapshot is 250.0
        )

    # 2. Tracker ID mismatch
    fraud_prov = SnapshotProvenanceContext(
        tracker_instance_id="tracker_fraudulent_id",
        snapshot_time=250.0,
        last_committed_time=200.0,
        committed_generation=bundle.provenance.committed_generation,
    )
    with pytest.raises(ValueError, match="Provenance mismatch"):
        sampler.sample_causal_neighborhood(
            bundle,
            seed_nodes={NODE_USER: torch.tensor([0])},
            provenance_context=fraud_prov,
        )


# 16. Snapshot and tracker generation mismatch
def test_snapshot_and_tracker_generation_mismatch(
    populated_tracker: TemporalGraphTracker,
) -> None:
    """Mismatched generation numbers must raise ValueError."""
    builder = HeteroGraphBuilder(populated_tracker)
    bundle = builder.build_as_of(250.0)

    stale_prov = SnapshotProvenanceContext(
        tracker_instance_id=bundle.provenance.tracker_instance_id,
        snapshot_time=250.0,
        last_committed_time=200.0,
        committed_generation=bundle.provenance.committed_generation + 10,
    )
    sampler = HeteroNeighborSampler(fanout=[5, 5], seed=42)
    with pytest.raises(ValueError, match="Generation mismatch"):
        sampler.sample_causal_neighborhood(
            bundle,
            seed_nodes={NODE_USER: torch.tensor([0])},
            provenance_context=stale_prov,
        )


# 17. No label access
def test_no_label_access() -> None:
    """Verify that HeteroNeighborSampler does not import or access Red Team labels."""
    from graphsentinel.graph import sampler

    module_source = inspect.getsource(sampler)
    assert "redteam" not in module_source.lower()
    assert "label" not in module_source.lower()
    assert "ground_truth" not in module_source.lower()


# 18. No leakage of validation/test observations into training-time samples
def test_no_leakage_of_val_test_observations() -> None:
    """Validation or test period events must never be included in training-time samples."""
    tracker = TemporalGraphTracker()
    # Training period (Days 0-7, up to t=604800)
    tracker.stage_event(100_000.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100_000.0)

    # Build snapshot as-of Day 7 query time (t=500_000.0)
    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(500_000.0)

    # Advance tracker into Validation period (Day 8, t=691200.0)
    tracker.stage_event(691_200.0, "U1", "C1", "C99_VAL")
    tracker.commit_timestamp_batch(691_200.0)

    sampler = HeteroNeighborSampler(fanout=[10, 10], seed=42)
    u1_id = tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
        query_time=500_000.0,
    )

    c99_id = tracker.indexer.lookup_host("C99_VAL")
    assert c99_id is not None
    assert c99_id not in subgraph.subgraph_data[NODE_HOST].node_id.tolist()


# 19. Duplicate seed capacity deduplication
def test_duplicate_seed_capacity_deduplication() -> None:
    """500 events sharing 5 unique hosts and 2 unique users with max_nodes=50 must not overflow."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U0", "H0", "H1")
    tracker.stage_event(100.0, "U1", "H2", "H3")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    # 500 events alternating between 2 users and 5 hosts
    user_tensor = torch.tensor([0, 1] * 250, dtype=torch.long)
    host_tensor = torch.tensor([0, 1, 2, 3, 4] * 100, dtype=torch.long)

    sampler = HeteroNeighborSampler(fanout=[5, 5], max_nodes=50, seed=42)
    # Total unique seeds = 2 + 5 = 7 <= 50. Must succeed without capacity overflow.
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={
            NODE_USER: user_tensor,
            NODE_HOST: host_tensor,
        },
    )

    assert subgraph.batch_size == 500
    assert len(subgraph.seed_node_dict[NODE_USER]) == 500
    assert len(subgraph.seed_node_dict[NODE_HOST]) == 500


# 20. Seed node overflow strict exception
def test_seed_node_overflow_strict_exception() -> None:
    """When unique seed node count exceeds max_nodes, raise an explicit ValueError."""
    dummy_graph = HeteroData()
    dummy_graph.snapshot_time = 150.0
    dummy_graph[NODE_USER].x = torch.zeros((100, 4))
    dummy_graph[NODE_HOST].x = torch.zeros((100, 4))

    sampler = HeteroNeighborSampler(max_nodes=50, seed=42)
    # 60 unique users > max_nodes (50)
    user_tensor = torch.arange(60, dtype=torch.long)

    with pytest.raises(ValueError, match="exceeds sampler max_nodes"):
        sampler.sample_causal_neighborhood(
            dummy_graph,
            seed_nodes={NODE_USER: user_tensor},
            query_time=150.0,
        )


# 21. Paired-edge consistency and slot accounting
def test_paired_edge_consistency_and_slot_accounting() -> None:
    """Forward edges retain reverse counterparts without consuming extra forward fanout slots."""
    tracker = TemporalGraphTracker()
    for i in range(5):
        tracker.stage_event(100.0, "U1", "H_SRC", f"H_DST_{i}")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    sampler = HeteroNeighborSampler(fanout=[3], seed=42)
    u1_id = tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
    )

    # 3 forward R1 edges sampled; exactly 3 reverse R1_REV edges retained
    assert subgraph.subgraph_data[REL_R1].edge_index.size(1) == 3
    assert subgraph.subgraph_data[REL_R1_REV].edge_index.size(1) == 3


# 22. Logical edge identity and reverse discovery
def test_logical_edge_identity_and_reverse_discovery() -> None:
    """Edges discovered in reverse retain both directions.

    Reciprocal R3 paths maintain distinct keys.
    """
    tracker = TemporalGraphTracker()
    # Host A communicates with Host B; Host B communicates with Host A
    tracker.stage_event(100.0, "U1", "HA", "HB")
    tracker.stage_event(100.0, "U2", "HB", "HA")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    ha_id = tracker.indexer.lookup_host("HA")
    assert ha_id is not None

    sampler = HeteroNeighborSampler(fanout=[10], seed=42)
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_HOST: torch.tensor([ha_id])},
    )

    # Both reciprocal paths (HA -> HB) and (HB -> HA) are retained in R3 and R3_REV
    assert subgraph.subgraph_data[REL_R3].edge_index.size(1) == 2
    assert subgraph.subgraph_data[REL_R3_REV].edge_index.size(1) == 2


# 23. R2 paired-edge and reverse discovery
def test_r2_paired_edge_and_reverse_discovery() -> None:
    """R2 (user -> originates_at -> host) and R2_rev maintain paired retention."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C_WORKSTATION", "C_SERVER")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    c_ws_id = tracker.indexer.lookup_host("C_WORKSTATION")
    assert c_ws_id is not None

    sampler = HeteroNeighborSampler(fanout=[5], seed=42)
    # Seed with the source workstation host
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_HOST: torch.tensor([c_ws_id])},
    )

    # Discovered via R2_REV (origin_of) -> must retain both R2 and R2_REV
    assert subgraph.subgraph_data[REL_R2].edge_index.size(1) == 1
    assert subgraph.subgraph_data[REL_R2_REV].edge_index.size(1) == 1


# 24. Subgraph truncation observability
def test_subgraph_truncation_observability() -> None:
    """Under aggressive max_nodes / max_edges limits, truncation triggers and metrics increment."""
    tracker = TemporalGraphTracker()
    for i in range(20):
        tracker.stage_event(100.0, "U1", "C_SRC", f"C_DST_{i}")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    u1_id = tracker.indexer.lookup_user("U1")
    assert u1_id is not None

    # Enforce strict capacity limit: max_nodes=5 (seed takes 1, only 4 more can be sampled)
    sampler = HeteroNeighborSampler(fanout=[15], max_nodes=5, seed=42)
    subgraph = sampler.sample_causal_neighborhood(
        bundle,
        seed_nodes={NODE_USER: torch.tensor([u1_id])},
    )

    # Total nodes must not exceed 5
    total_nodes = (
        subgraph.subgraph_data[NODE_USER].node_id.numel()
        + subgraph.subgraph_data[NODE_HOST].node_id.numel()
    )
    assert total_nodes <= 5
    assert sampler.subgraph_truncation_event_count > 0
    assert sampler.metrics.dropped_nodes_count > 0


# Bounded Benchmark Test
def test_bounded_benchmark_performance() -> None:
    """Benchmark sampler runtime and memory footprint on a synthetic controlled graph."""
    tracker = TemporalGraphTracker()
    # Construct synthetic graph with 1,000 events across 50 users and 200 hosts
    # Group into 10 timestamp batches (t=100.0 to 190.0)
    for t_step in range(100, 200, 10):
        t = float(t_step)
        for i in range(100):
            u = f"USER_{(t_step + i) % 50}"
            src = f"HOST_SRC_{(t_step + i) % 50}"
            dst = f"HOST_DST_{(t_step + i) % 200}"
            tracker.stage_event(t, u, src, dst)
        tracker.commit_timestamp_batch(t)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(250.0)

    sampler = HeteroNeighborSampler(fanout=[15, 10], seed=42)

    # Create batch of 256 events (simulating typical GNN training batch)
    u_ids = [tracker.indexer.lookup_user(f"USER_{i % 50}") for i in range(256)]
    h_ids = [tracker.indexer.lookup_host(f"HOST_SRC_{i % 50}") for i in range(256)]

    seeds = {
        NODE_USER: torch.tensor(u_ids, dtype=torch.long),
        NODE_HOST: torch.tensor(h_ids, dtype=torch.long),
    }

    # 1. Measure pure execution timing without allocation tracing overhead
    t0 = time.perf_counter()
    subgraph = sampler.sample_causal_neighborhood(bundle, seed_nodes=seeds)
    t1 = time.perf_counter()
    duration_ms = (t1 - t0) * 1000.0

    # 2. Measure peak memory footprint with tracemalloc
    tracemalloc.start()
    _ = sampler.sample_causal_neighborhood(bundle, seed_nodes=seeds)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_memory_mb = peak_bytes / (1024.0 * 1024.0)

    # Assert bounded performance: runtime < 50ms and peak memory < 20MB
    assert duration_ms < 50.0, f"Sampling took {duration_ms:.2f} ms (expected < 50 ms)"
    assert peak_memory_mb < 20.0, f"Peak memory was {peak_memory_mb:.2f} MB (expected < 20 MB)"
    assert subgraph.batch_size == 256
