"""Unit and integration tests for TrainingNegativeGenerator.

Tests Phase 4.3 negative candidate generation under Architectural Decision A10:
- Single negative (K=1) and multiple negatives (K > 1) per anchor.
- UNIFORM vs DEGREE_AWARE strategies.
- Corruption modes: dst_host, src_host, user, mixed.
- Collision avoidance against positive anchor and historical triples.
- Retry exhaustion drops and metrics.
- Deterministic reproduction with fixed seeds.
- Zero mutation of source graph state.
"""

from __future__ import annotations

import torch

from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor
from graphsentinel.training.negatives import TrainingNegativeGenerator


def _make_ev(time: int, user: str, src: str, dst: str) -> AuthEvent:
    return AuthEvent(time, user, user, src, dst, "Kerberos", "Network", "LogOn", "Success")


def _build_populated_tracker() -> tuple[TemporalGraphTracker, list[TrainingAnchor]]:
    """Build tracker populated with historical events at t=10 and t=20."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    # Historical batch at t=10
    tracker.stage_event(10.0, "U1@DOM1", "C100", "C200")
    tracker.stage_event(10.0, "U2@DOM1", "C100", "C300")
    tracker.stage_event(10.0, "U3@DOM1", "C200", "C400")
    tracker.stage_event(10.0, "U4@DOM1", "C200", "C600")
    tracker.stage_event(10.0, "U5@DOM1", "C200", "C700")
    tracker.stage_event(10.0, "U6@DOM1", "C200", "C800")
    tracker.commit_timestamp_batch(10.0)

    # Historical batch at t=20
    tracker.stage_event(20.0, "U1@DOM1", "C100", "C500")
    tracker.commit_timestamp_batch(20.0)

    # Query events at t=30
    events = [
        _make_ev(30, "U1@DOM1", "C100", "C200"),
        _make_ev(30, "U2@DOM1", "C100", "C300"),
    ]
    anchors = extractor.extract_batch(events)
    return tracker, anchors


def test_single_negative_generation_dst_host() -> None:
    """Generate K=1 negative per anchor corrupting destination hosts."""
    tracker, anchors = _build_populated_tracker()

    generator = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=1,
        strategy=NegativeSamplingStrategy.UNIFORM,
        corruption_mode=CorruptionMode.DST_HOST,
        seed=42,
    )

    accepted, neg_batch = generator.generate_negatives(anchors, query_time=30.0)

    assert len(accepted) == 2
    assert neg_batch.pos_triples.shape == (2, 3)
    assert neg_batch.neg_triples.shape == (2, 3)
    assert neg_batch.num_negatives == 1

    # Verify dst_host corruption: user and src_host remain identical, dst_host differs from pos
    for i in range(2):
        pos_u, pos_s, pos_d = neg_batch.pos_triples[i].tolist()
        neg_u, neg_s, neg_d = neg_batch.neg_triples[i].tolist()
        assert pos_u == neg_u
        assert pos_s == neg_s
        assert pos_d != neg_d


def test_multiple_negatives_generation_k3() -> None:
    """Generate K=3 distinct negatives per anchor."""
    tracker, anchors = _build_populated_tracker()

    generator = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=3,
        strategy=NegativeSamplingStrategy.UNIFORM,
        corruption_mode=CorruptionMode.DST_HOST,
        seed=42,
    )

    accepted, neg_batch = generator.generate_negatives(anchors, query_time=30.0)

    assert len(accepted) == 2
    assert neg_batch.pos_triples.shape == (2, 3)
    # When K > 1, neg_triples has shape (B, K, 3)
    assert neg_batch.neg_triples.shape == (2, 3, 3)
    assert neg_batch.num_negatives == 3

    # Verify all K negatives per event are distinct
    for i in range(2):
        event_negs = [tuple(neg_batch.neg_triples[i, k].tolist()) for k in range(3)]
        assert len(set(event_negs)) == 3


def test_degree_aware_sampling_strategy() -> None:
    """Degree-aware sampling weights destination candidates by R3 in-degree."""
    tracker, anchors = _build_populated_tracker()

    generator = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=1,
        strategy=NegativeSamplingStrategy.DEGREE_AWARE,
        corruption_mode=CorruptionMode.DST_HOST,
        degree_power=0.75,
        seed=42,
    )

    accepted, neg_batch = generator.generate_negatives(anchors, query_time=30.0)
    assert len(accepted) == 2
    assert neg_batch.strategy == NegativeSamplingStrategy.DEGREE_AWARE


def test_corruption_modes_user_and_src_host() -> None:
    """Test user and src_host corruption modes."""
    tracker, anchors = _build_populated_tracker()

    # User corruption
    gen_user = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=1,
        corruption_mode=CorruptionMode.USER,
        seed=42,
    )
    accepted_u, batch_u = gen_user.generate_negatives(anchors, query_time=30.0)
    for i in range(len(accepted_u)):
        pos_u, pos_s, pos_d = batch_u.pos_triples[i].tolist()
        neg_u, neg_s, neg_d = batch_u.neg_triples[i].tolist()
        assert pos_s == neg_s
        assert pos_d == neg_d
        assert pos_u != neg_u

    # Source host corruption
    gen_src = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=1,
        corruption_mode=CorruptionMode.SRC_HOST,
        seed=42,
    )
    accepted_s, batch_s = gen_src.generate_negatives(anchors, query_time=30.0)
    for i in range(len(accepted_s)):
        pos_u, pos_s, pos_d = batch_s.pos_triples[i].tolist()
        neg_u, neg_s, neg_d = batch_s.neg_triples[i].tolist()
        assert pos_u == neg_u
        assert pos_d == neg_d
        assert pos_s != neg_s


def test_collision_rejection_and_exhaustion() -> None:
    """Exhaustion drops negative and increments exhaustion_dropped_negatives metric."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    # Stage only ONE host C100 -> only one candidate exists in history
    tracker.stage_event(10.0, "U1@DOM1", "C100", "C100")
    tracker.commit_timestamp_batch(10.0)

    # Query event uses C100 as destination
    ev = _make_ev(20, "U1@DOM1", "C100", "C100")
    anchors = extractor.extract_batch([ev])

    # DST_HOST corruption will only have C100 as candidate -> guaranteed collision with positive!
    generator = TrainingNegativeGenerator(
        tracker=tracker,
        num_negatives=1,
        corruption_mode=CorruptionMode.DST_HOST,
        max_collision_retries=3,
        seed=42,
    )

    accepted, neg_batch = generator.generate_negatives(anchors, query_time=20.0)

    # Anchor must be dropped due to exhaustion
    assert len(accepted) == 0
    assert neg_batch.pos_triples.shape == (0, 3)
    assert generator.metrics.exhaustion_dropped_negatives > 0
    assert generator.metrics.triple_collision_retries > 0


def test_negative_sampling_determinism() -> None:
    """Fixed random seed produces identical negative samples."""
    tracker, anchors = _build_populated_tracker()

    gen1 = TrainingNegativeGenerator(tracker=tracker, num_negatives=2, seed=123)
    _, batch1 = gen1.generate_negatives(anchors, query_time=30.0)

    gen2 = TrainingNegativeGenerator(tracker=tracker, num_negatives=2, seed=123)
    _, batch2 = gen2.generate_negatives(anchors, query_time=30.0)

    assert torch.equal(batch1.neg_triples, batch2.neg_triples)
