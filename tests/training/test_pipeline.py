"""Unit and integration tests for TemporalTrainingDataPipeline.

Tests Phase 4.3 pipeline under Architectural Decision A10 and Methodological Decision D4:
- Strict temporal causality: edge_timestamp < query_time.
- Query event exclusion from pre-update historical context.
- Atomic timestamp-batch commit semantics.
- Forward and reverse relation pairing.
- End-to-end training batch compatibility with HeteroGraphSAGE and HeteroGAT.
- Contrastive loss gradient verification with MarginRankingLoss.
- Pipeline telemetry and provenance validation.
"""

from __future__ import annotations

import torch

from graphsentinel.graph.schema import (
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.models.loss import MarginRankingLoss
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.collator import extract_batch_node_embeddings
from graphsentinel.training.pipeline import (
    PipelineConfig,
    TemporalTrainingDataPipeline,
)


def _make_ev(time: int, user: str, src: str, dst: str) -> AuthEvent:
    return AuthEvent(time, user, user, src, dst, "Kerberos", "Network", "LogOn", "Success")


def _generate_synthetic_stream() -> list[AuthEvent]:
    """Generate synthetic sequence of events spanning multiple timestamps."""
    events = [
        # Timestamp t=10: initial connectivity
        _make_ev(10, "U1@DOM1", "C100", "C200"),
        _make_ev(10, "U2@DOM1", "C100", "C300"),
        _make_ev(10, "U3@DOM1", "C200", "C400"),
        _make_ev(10, "U4@DOM1", "C200", "C500"),
        _make_ev(10, "U5@DOM1", "C200", "C600"),
        # Timestamp t=20: second wave
        _make_ev(20, "U1@DOM1", "C100", "C400"),
        _make_ev(20, "U2@DOM1", "C100", "C500"),
        # Timestamp t=30: third wave
        _make_ev(30, "U1@DOM1", "C100", "C200"),
        _make_ev(30, "U3@DOM1", "C200", "C600"),
    ]
    return events


def test_pipeline_strict_temporal_causality() -> None:
    """All sampled edges in every batch must satisfy edge_last_seen_time < query_time."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    batches = list(pipeline.stream_batches(events))
    assert len(batches) > 0

    for batch in batches:
        q_time = batch.query_time
        subgraph_data = batch.subgraph.subgraph_data

        for rel in (REL_R1, REL_R2, REL_R3):
            if rel in subgraph_data.edge_types:
                edge_attr = subgraph_data[rel].edge_attr
                if edge_attr is not None and edge_attr.size(0) > 0:
                    # Column 2 is last_seen_time
                    last_seen = edge_attr[:, 2]
                    assert (last_seen < q_time).all(), (
                        f"Causality violation in rel {rel}: edge last_seen >= query_time {q_time}"
                    )


def test_pipeline_query_event_exclusion_from_history() -> None:
    """Query event must not exist in its own pre-query historical context."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    for batch in pipeline.stream_batches(events):
        q_time = batch.query_time
        # At query time, tracker's last committed timestamp must be strictly less than query_time
        assert pipeline.tracker.last_committed_time < q_time


def test_pipeline_forward_reverse_relation_pairing() -> None:
    """Subgraphs sampled by pipeline preserve forward and reverse relation symmetry."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    for batch in pipeline.stream_batches(events):
        data = batch.subgraph.subgraph_data

        # Check atomic pairing: |R1| == |R1_rev|, |R2| == |R2_rev|, |R3| == |R3_rev|
        if REL_R1 in data.edge_types and REL_R1_REV in data.edge_types:
            assert data[REL_R1].edge_index.size(1) == data[REL_R1_REV].edge_index.size(1)
        if REL_R2 in data.edge_types and REL_R2_REV in data.edge_types:
            assert data[REL_R2].edge_index.size(1) == data[REL_R2_REV].edge_index.size(1)
        if REL_R3 in data.edge_types and REL_R3_REV in data.edge_types:
            assert data[REL_R3].edge_index.size(1) == data[REL_R3_REV].edge_index.size(1)


def test_pipeline_graphsage_forward_and_loss_backward() -> None:
    """Pipeline batches feed into HeteroGraphSAGE and compute valid loss gradients."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, num_negatives=1, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2, dropout=0.0)
    scoring_head = TripartiteEventScoringHead(hidden_dim=32)
    loss_fn = MarginRankingLoss(margin=1.0)

    batches = list(pipeline.stream_batches(events))
    assert len(batches) > 0

    for batch in batches:
        pos_emb, neg_emb = extract_batch_node_embeddings(model, batch)

        # Decision A10 scoring: S(e) = f(h_user, h_src_host, h_dst_host)
        s_pos = scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])
        s_neg = scoring_head(neg_emb[0], neg_emb[1], neg_emb[2])

        loss = loss_fn(s_pos, s_neg)
        assert torch.isfinite(loss), f"Loss is non-finite: {loss}"

        loss.backward()

        # Check gradients exist and are finite
        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        for param in scoring_head.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()

        model.zero_grad()
        scoring_head.zero_grad()


def test_pipeline_gat_forward_and_loss_backward_multiple_negatives() -> None:
    """Pipeline batches with K=2 negatives feed into HeteroGAT and compute valid loss gradients."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, num_negatives=2, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    model = HeteroGAT(hidden_dim=32, num_layers=2, heads=2, head_dim=16, dropout=0.0)
    scoring_head = TripartiteEventScoringHead(hidden_dim=32)
    loss_fn = MarginRankingLoss(margin=1.0)

    batches = list(pipeline.stream_batches(events))
    assert len(batches) > 0

    for batch in batches:
        assert batch.num_negatives == 2
        pos_emb, neg_emb = extract_batch_node_embeddings(model, batch)

        # Positive score: (B, 1)
        s_pos = scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])

        # Negative scores: (B, K, dim) -> flatten to (B * K, dim) -> score -> view (B, K)
        b = batch.batch_size
        k = batch.num_negatives
        dim = 32

        flat_neg_u = neg_emb[0].view(b * k, dim)
        flat_neg_s = neg_emb[1].view(b * k, dim)
        flat_neg_d = neg_emb[2].view(b * k, dim)

        s_neg = scoring_head(flat_neg_u, flat_neg_s, flat_neg_d).view(b, k)

        loss = loss_fn(s_pos, s_neg)
        assert torch.isfinite(loss)

        loss.backward()

        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        for param in scoring_head.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()

        model.zero_grad()
        scoring_head.zero_grad()


def test_pipeline_telemetry_accuracy() -> None:
    """Pipeline tracks telemetry accurate to streaming events."""
    events = _generate_synthetic_stream()
    config = PipelineConfig(batch_size=4, fanout=[10, 5], seed=42)
    pipeline = TemporalTrainingDataPipeline(config=config)

    _ = list(pipeline.stream_batches(events))
    telemetry = pipeline.telemetry

    assert telemetry.total_events_read == len(events)
    assert telemetry.valid_logon_anchors == len(events)
    assert telemetry.batches_generated > 0
    assert telemetry.subgraphs_sampled > 0
    assert telemetry.finalized_at_utc is not None
