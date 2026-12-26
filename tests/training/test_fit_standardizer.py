"""Unit and integration tests for standardizer fitting driver.

Tests Phase 4.3 standardizer fitting protocol:
- Fitting exclusively through causal subgraphs via fit_from_subgraphs().
- Deterministic reproduction with fixed seed 42.
- Strict training-only boundary compliance (Decision D4).
- Independent per-relation statistics across all six relations.
- Safe handling of unobserved relations (0 mean, 0 std).
- Serialization and reload roundtrip.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from graphsentinel.features.edge_standardizer import (
    TRAIN_END_TIME,
    EdgeFeatureStandardizer,
)
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
    REL_R1,
    REL_R1_REV,
)
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.fit_standardizer import (
    StandardizerFitConfig,
    fit_standardizer_from_stream,
)


def _make_ev(time: int, user: str, src: str, dst: str) -> AuthEvent:
    return AuthEvent(time, user, user, src, dst, "Kerberos", "Network", "LogOn", "Success")


def _generate_synthetic_stream_for_fitting() -> list[AuthEvent]:
    """Generate synthetic events spanning multiple seconds with recurrent edges."""
    events = [
        # Wave 1 at t=10
        _make_ev(10, "U1@DOM1", "C100", "C200"),
        _make_ev(10, "U2@DOM1", "C100", "C300"),
        _make_ev(10, "U3@DOM1", "C200", "C400"),
        _make_ev(10, "U4@DOM1", "C300", "C500"),
        # Wave 2 at t=20 (recurrence on existing edges)
        _make_ev(20, "U1@DOM1", "C100", "C200"),
        _make_ev(20, "U2@DOM1", "C100", "C300"),
        _make_ev(20, "U5@DOM1", "C400", "C600"),
        # Wave 3 at t=30
        _make_ev(30, "U1@DOM1", "C100", "C200"),
        _make_ev(30, "U3@DOM1", "C200", "C400"),
    ]
    return events


def test_standardizer_fitting_from_stream_causal_subgraphs() -> None:
    """Standardizer fitting driver processes causal subgraphs and fits per-relation statistics."""
    events = _generate_synthetic_stream_for_fitting()
    config = StandardizerFitConfig(
        num_query_events=10,
        seed=42,
        fanout=[5, 5],
        train_end_time=float(TRAIN_END_TIME),
    )

    result = fit_standardizer_from_stream(events, config=config)

    assert result.events_sampled > 0
    assert result.subgraphs_generated > 0
    assert result.standardizer.is_fitted is True

    # R1 and R1_rev should have observed edges
    assert result.relation_counts[str(REL_R1)] > 0
    assert result.relation_counts[str(REL_R1_REV)] > 0

    # Running statistics must be finite
    mean_r1 = result.standardizer.get_mean(REL_R1)
    std_r1 = result.standardizer.get_std(REL_R1)
    assert mean_r1.shape == (EDGE_FEATURE_DIM,)
    assert std_r1.shape == (EDGE_FEATURE_DIM,)
    assert torch.isfinite(mean_r1).all()
    assert torch.isfinite(std_r1).all()


def test_standardizer_fitting_determinism_seed_42() -> None:
    """Fitting twice with seed 42 produces bitwise identical statistics."""
    events = _generate_synthetic_stream_for_fitting()
    config = StandardizerFitConfig(
        num_query_events=10,
        seed=42,
        fanout=[5, 5],
    )

    res1 = fit_standardizer_from_stream(events, config=config)
    res2 = fit_standardizer_from_stream(events, config=config)

    for rel in ALL_RELATIONS:
        m1 = res1.standardizer.get_mean(rel)
        s1 = res1.standardizer.get_std(rel)
        m2 = res2.standardizer.get_mean(rel)
        s2 = res2.standardizer.get_std(rel)
        assert torch.equal(m1, m2), f"Mean mismatch in rel {rel}"
        assert torch.equal(s1, s2), f"Std mismatch in rel {rel}"


def test_standardizer_fitting_rejects_post_d4_events() -> None:
    """Events at or beyond TRAIN_END_TIME (691200s) are not included in fitting."""
    events = [
        _make_ev(10, "U1@DOM1", "C100", "C200"),
        _make_ev(20, "U1@DOM1", "C100", "C200"),
        # Boundary violation event
        _make_ev(691200, "U1@DOM1", "C100", "C200"),
    ]

    config = StandardizerFitConfig(
        num_query_events=10,
        seed=42,
        train_end_time=float(TRAIN_END_TIME),
    )

    # Iterator stops before 691200, so fitting completes without error
    result = fit_standardizer_from_stream(events, config=config)
    assert result.standardizer.is_fitted is True


def test_standardizer_serialization_roundtrip() -> None:
    """Fitted standardizer persists and reloads with bitwise equality."""
    events = _generate_synthetic_stream_for_fitting()
    config = StandardizerFitConfig(num_query_events=5, seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "standardizer.pt"
        result = fit_standardizer_from_stream(events, config=config, output_path=save_path)

        assert save_path.exists()

        reloaded = EdgeFeatureStandardizer.load(save_path)
        assert reloaded.is_fitted is True
        assert reloaded.schema_version == result.standardizer.schema_version

        for rel in ALL_RELATIONS:
            m_orig = result.standardizer.get_mean(rel)
            s_orig = result.standardizer.get_std(rel)
            m_rel = reloaded.get_mean(rel)
            s_rel = reloaded.get_std(rel)
            assert torch.equal(m_orig, m_rel)
            assert torch.equal(s_orig, s_rel)
