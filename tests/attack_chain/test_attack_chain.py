"""Synthetic unit tests for deterministic correlative attack-chain reconstruction."""

from __future__ import annotations

import pytest

from graphsentinel.attack_chain import AttackChainReconstructor
from graphsentinel.explainability.subgraph_extractor import CausalSubgraphEvidence
from graphsentinel.utils.chronological import TEST_START_TIME, time_to_day


def _alert(
    t: int,
    user: str,
    src: str,
    dst: str,
    eid: str,
    *,
    anom: float = 2.0,
) -> dict[str, object]:
    return {
        "time": t,
        "day_index": time_to_day(t),
        "src_user": user,
        "dst_user": user,
        "src_computer": src,
        "dst_computer": dst,
        "event_id": eid,
        "compatibility_score": -anom,
        "anomaly_score": anom,
        "rank": 1,
        "stream_seq": 0,
    }


def test_attack_chain_correlation_criteria_window_and_unconfirmed_status() -> None:
    """Verify user/pivot/src/dst correlation, window bounds, determinism, & unconfirmed status."""
    alerts = [
        _alert(100, "U1@DOM1", "C1", "C2", "e1", anom=1.5),
        # shared_user + host_pivot_candidate (C2):
        _alert(200, "U1@DOM1", "C2", "C3", "e2", anom=3.2),
        _alert(250, "U2@DOM1", "C1", "C4", "e3", anom=2.1),  # shared_src_host (C1) with e1
        _alert(300, "U3@DOM1", "C8", "C4", "e4", anom=2.5),  # shared_dst_host (C4) with e3
        _alert(9000, "U1@DOM1", "C3", "C9", "e5_outside"),   # outside 3600s window from 100..300
    ]
    ctx_map = {
        "e1": CausalSubgraphEvidence(
            available=True,
            status="complete",
            reconstruction_mode="test",
            as_of_strict_upper_bound=100,
            tripartite_edge_history={"R1_user_to_dst": {"historical": False, "count": 0}},
        ),
        "e2": CausalSubgraphEvidence(
            available=True,
            status="complete",
            reconstruction_mode="test",
            as_of_strict_upper_bound=200,
            tripartite_edge_history={"R1_user_to_dst": {"historical": True, "count": 4}},
        ),
    }

    chains_a = AttackChainReconstructor.reconstruct(
        alerts, chain_window_seconds=3600, min_chain_len=2, context_by_event_id=ctx_map
    )
    chains_b = AttackChainReconstructor.reconstruct(
        list(reversed(alerts)),
        chain_window_seconds=3600,
        min_chain_len=2,
        context_by_event_id=ctx_map,
    )
    assert len(chains_a) == 1
    assert [c.to_dict() for c in chains_a] == [c.to_dict() for c in chains_b]

    ch = chains_a[0]
    assert ch.confirmation_status == "correlative_candidate_only"
    assert ch.is_confirmed_lateral_movement is False
    assert ch.event_ids == ("e1", "e2", "e3", "e4")
    assert ch.start_time == 100
    assert ch.end_time == 300
    assert ch.duration_seconds == 200
    assert ch.min_anomaly_score == pytest.approx(1.5)
    assert ch.max_anomaly_score == pytest.approx(3.2)
    assert ch.relationship_novelty_summary == {
        "first_seen_r1": 1,
        "repeated_r1": 1,
        "unknown_without_state": 2,
    }

    link_types_all = {lt for lnk in ch.links for lt in lnk.link_types}
    assert {"shared_user", "host_pivot_candidate", "shared_src_host", "shared_dst_host"}.issubset(
        link_types_all
    )


def test_attack_chain_rejects_test_partition() -> None:
    """Reject any alert timestamp inside protected D4 Test interval [1036800, 1296000)."""
    with pytest.raises(ValueError, match="Test partition"):
        AttackChainReconstructor.reconstruct(
            [
                _alert(TEST_START_TIME, "U1@DOM1", "C1", "C2", "e_t1"),
                _alert(TEST_START_TIME + 10, "U1@DOM1", "C2", "C3", "e_t2"),
            ]
        )
