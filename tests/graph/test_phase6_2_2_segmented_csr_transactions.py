"""Phase 6.2.2 regression tests for Two-Tier Segmented CSR storage and transaction safety."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pytest
import torch

from graphsentinel.graph.edge_history import COLD_START_ATTRIBUTES, AsOfEdgeHistory
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    FORWARD_RELATIONS,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R2,
    REL_R3,
    REVERSE_RELATION_MAP,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


def _legacy_expected_neighbors(
    tracker_legacy: TemporalGraphTracker,
) -> dict[tuple[str, str, str], dict[int, list[int]]]:
    """Compute ground-truth sorted neighbor IDs per (rel, node_id) from legacy _history."""
    out: dict[tuple[str, str, str], dict[int, set[int]]] = {
        rel: defaultdict(set) for rel in ALL_RELATIONS
    }
    for fwd_rel in FORWARD_RELATIONS:
        rev_rel = REVERSE_RELATION_MAP[fwd_rel]
        for u_id, v_id in tracker_legacy.edge_history._history[fwd_rel]:
            out[fwd_rel][u_id].add(v_id)
            out[rev_rel][v_id].add(u_id)
    return {
        rel: {node_id: sorted(nbrs) for node_id, nbrs in node_map.items()}
        for rel, node_map in out.items()
    }


def _snapshot_csr_refs_and_values(
    history: AsOfEdgeHistory,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Capture both object identities and deep copies of all 6 CSR views."""
    snap: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rel, view in history._csr.items():
        snap[rel] = {
            "indptr_id": id(view.base_indptr),
            "nbr_id": id(view.base_nbr),
            "slot_id": id(view.base_slot),
            "indptr": view.base_indptr.copy(),
            "nbr": view.base_nbr.copy(),
            "slot": view.base_slot.copy(),
            "delta_nbrs": {k: list(v) for k, v in view.delta_nbrs.items()},
            "delta_slots": {k: list(v) for k, v in view.delta_slots.items()},
            "delta_count": view.delta_count,
        }
    return snap


def test_csr_six_relation_exact_equality_against_legacy() -> None:
    """All 6 CSR relations match legacy edge history before, during, and after compaction."""
    legacy = TemporalGraphTracker(compact_mode=False)
    compact = TemporalGraphTracker(compact_mode=True, compaction_threshold=6)

    waves = [
        (10.0, [("U0", "H0", "H1"), ("U1", "H1", "H2"), ("U0", "H2", "H0")]),
        (20.0, [("U0", "H0", "H1"), ("U2", "H0", "H3"), ("U1", "H3", "H1")]),
        (30.0, [("U3", "H4", "H4"), ("U0", "H1", "H3"), ("U2", "H2", "H3")]),
    ]
    for ts, evs in waves:
        for u, s, d in evs:
            legacy.stage_event(ts, u, s, d)
            compact.stage_event(ts, u, s, d)
        legacy.commit_timestamp_batch(ts)
        compact.commit_timestamp_batch(ts)

        # Verify CSR dtypes and 6-relation exact equality after every committed wave
        for rel in ALL_RELATIONS:
            view = compact.edge_history._csr[rel]
            assert view.base_indptr.dtype == np.int64
            assert view.base_nbr.dtype == np.uint32
            assert view.base_slot.dtype == np.int32

        expected = _legacy_expected_neighbors(legacy)
        for rel in ALL_RELATIONS:
            max_nid = max(
                legacy.indexer.num_users,
                legacy.indexer.num_hosts,
            )
            for nid in range(max_nid):
                csr_nbrs = sorted(compact.edge_history.iter_neighbor_ids(rel, nid))
                leg_nbrs = expected[rel].get(nid, [])
                assert csr_nbrs == leg_nbrs
                assert compact.edge_history.get_neighbor_degree(rel, nid) == len(leg_nbrs)

    # Explicit compaction produces sorted base_nbr and clears deltas while matching legacy
    compact.compact_history()
    assert compact.edge_history.get_csr_stats()["total_delta_edges"] == 0
    expected = _legacy_expected_neighbors(legacy)
    for rel in ALL_RELATIONS:
        view = compact.edge_history._csr[rel]
        assert view.delta_count == 0
        for nid in range(max(legacy.indexer.num_users, legacy.indexer.num_hosts)):
            b_nbr, _, d_nbr, _ = compact.edge_history.get_neighbor_slices(rel, nid)
            assert not d_nbr
            assert b_nbr.tolist() == expected[rel].get(nid, [])


def test_csr_existing_edge_recurrence_updates_preserve_csr() -> None:
    """Recurring-edge updates mutate store counts/timestamps without modifying Tier 1/2 CSR."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    before = _snapshot_csr_refs_and_values(tracker.edge_history)
    r1_count_before, r1_first_before, r1_last_before, _ = tracker.edge_history.get_as_of(
        REL_R1,
        tracker.indexer.lookup_user("U0"),  # type: ignore[arg-type]
        tracker.indexer.lookup_host("H1"),  # type: ignore[arg-type]
        15.0,
    )
    assert r1_count_before == 1

    # Recur on all three forward relations across t=20 and t=30
    tracker.stage_event(20.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(20.0)
    tracker.stage_event(30.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(30.0)

    after = _snapshot_csr_refs_and_values(tracker.edge_history)
    for rel in ALL_RELATIONS:
        assert after[rel]["indptr_id"] == before[rel]["indptr_id"]
        assert after[rel]["nbr_id"] == before[rel]["nbr_id"]
        assert after[rel]["slot_id"] == before[rel]["slot_id"]
        assert after[rel]["delta_count"] == 0

    cnt, first_t, last_t, log_dt = tracker.edge_history.get_as_of(
        REL_R1,
        tracker.indexer.lookup_user("U0"),  # type: ignore[arg-type]
        tracker.indexer.lookup_host("H1"),  # type: ignore[arg-type]
        40.0,
    )
    assert cnt == 3
    assert first_t == r1_first_before == 10.0
    assert r1_last_before == 10.0
    assert last_t == 30.0
    assert math.isclose(log_dt, math.log1p(10.0), rel_tol=1e-7)


def test_csr_new_edge_insertion_and_tier_promotion() -> None:
    """New edges append only to Tier 2 deltas until compaction merges them into sorted Tier 1."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H5")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    base_refs = _snapshot_csr_refs_and_values(tracker.edge_history)
    tracker.stage_event(20.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(20.0)

    stats_pre = tracker.edge_history.get_csr_stats()
    assert stats_pre["total_base_edges"] == 6
    assert stats_pre["total_delta_edges"] == 4  # R1+rev and R3+rev are new; R2(U0, H0) recurs
    for rel in ALL_RELATIONS:
        assert id(tracker.edge_history._csr[rel].base_nbr) == base_refs[rel]["nbr_id"]

    # Promote deltas into sorted Tier 1 CSR
    compacted = tracker.compact_history()
    assert compacted == 4
    stats_post = tracker.edge_history.get_csr_stats()
    assert stats_post["total_base_edges"] == 10
    assert stats_post["total_delta_edges"] == 0

    u0 = tracker.indexer.lookup_user("U0")
    h1 = tracker.indexer.lookup_host("H1")
    h5 = tracker.indexer.lookup_host("H5")
    assert u0 is not None and h1 is not None and h5 is not None
    b_nbr, _, d_nbr, _ = tracker.edge_history.get_neighbor_slices(REL_R1, u0)
    assert not d_nbr
    assert b_nbr.tolist() == sorted([h1, h5])


def test_staged_event_invisibility_in_csr_and_accessors() -> None:
    """Uncommitted staged events remain completely invisible across CSR accessors and samplers."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    snap_before = _snapshot_csr_refs_and_values(tracker.edge_history)
    tracker.stage_event(20.0, "U0", "H0", "H1")  # recurring
    tracker.stage_event(20.0, "U_NEW", "H0", "H_NEW")  # brand new

    u0 = tracker.indexer.lookup_user("U0")
    u_new = tracker.indexer.lookup_user("U_NEW")
    h0 = tracker.indexer.lookup_host("H0")
    assert u0 is not None and u_new is not None and h0 is not None

    assert list(tracker.edge_history.iter_neighbor_ids(REL_R1, u_new)) == []
    assert tracker.edge_history.get_neighbor_degree(REL_R1, u_new) == 0
    assert tracker.get_host_distinct_hosts_contacted(h0) == 1.0
    h1 = tracker.indexer.lookup_host("H1")
    assert h1 is not None
    assert tracker.edge_history.get_as_of(REL_R1, u0, h1, 20.0)[0] == 1

    sampler = HeteroNeighborSampler(fanout=[15, 10], seed=42)
    sub = sampler.sample_causal_neighborhood(
        None,
        {NODE_USER: torch.tensor([u0]), NODE_HOST: torch.tensor([h0])},
        query_time=20.0,
        tracker=tracker,
    )
    assert sub.subgraph_data[NODE_USER].node_id.tolist() == [u0]
    assert tracker.edge_history.get_csr_stats()["total_delta_edges"] == 0
    assert _snapshot_csr_refs_and_values(tracker.edge_history)[REL_R1]["delta_count"] == 0
    assert snap_before[REL_R1]["nbr"].tolist() == (
        tracker.edge_history._csr[REL_R1].base_nbr.tolist()
    )


def test_lifo_rollback_after_failed_commit_for_new_and_recurring_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed commits roll back both Tier 2 new edges and store recurring mutations cleanly."""
    tracker = TemporalGraphTracker(compact_mode=True)
    # Tier 1 committed at t=10
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    # Tier 2 delta committed at t=15 (mixed Tier 1 + Tier 2 before failure)
    tracker.stage_event(15.0, "U1", "H0", "H2")
    tracker.commit_timestamp_batch(15.0)

    state_before = tracker.to_state_dict()
    csr_before = _snapshot_csr_refs_and_values(tracker.edge_history)
    r1_size_before = tracker.edge_history._stores[REL_R1].size
    r3_size_before = tracker.edge_history._stores[REL_R3].size

    # Stage t=20 containing: repeated Tier 1 edge + Tier 2 edge + brand new edge
    tracker.stage_event(20.0, "U0", "H0", "H1")
    tracker.stage_event(20.0, "U0", "H0", "H1")  # duplicate within failed batch
    tracker.stage_event(20.0, "U1", "H0", "H2")
    tracker.stage_event(20.0, "U2", "H3", "H4")

    # Attempting to compact or serialize while staged events exist raises explicitly
    with pytest.raises(RuntimeError, match="staged"):
        tracker.compact_history()
    with pytest.raises(RuntimeError, match="uncommitted"):
        tracker.to_state_dict()

    # Inject RuntimeError mid-commit after the 3rd event starts mutating
    orig_record = tracker.edge_history.record_occurrence_compact
    call_count = 0

    def _fail_late(rel: Any, src_id: int, dst_id: int, t: float) -> Any:
        nonlocal call_count
        call_count += 1
        # Compaction inside active transaction must also be rejected
        with pytest.raises(RuntimeError, match="transaction is active"):
            tracker.edge_history.compact()
        if call_count >= 10:
            raise RuntimeError("Simulated mid-transaction hardware error")
        return orig_record(rel, src_id, dst_id, t)

    monkeypatch.setattr(tracker.edge_history, "record_occurrence_compact", _fail_late)
    with pytest.raises(RuntimeError, match="Simulated mid-transaction hardware error"):
        tracker.commit_timestamp_batch(20.0)
    monkeypatch.undo()

    assert not tracker.edge_history.in_transaction
    assert tracker.last_committed_time == 15.0
    assert tracker.committed_generation == state_before["committed_generation"]
    assert tracker.edge_history._stores[REL_R1].size == r1_size_before
    assert tracker.edge_history._stores[REL_R3].size == r3_size_before

    csr_after = _snapshot_csr_refs_and_values(tracker.edge_history)
    for rel in ALL_RELATIONS:
        assert csr_after[rel]["indptr_id"] == csr_before[rel]["indptr_id"]
        assert csr_after[rel]["delta_nbrs"] == csr_before[rel]["delta_nbrs"]
        assert csr_after[rel]["delta_slots"] == csr_before[rel]["delta_slots"]
        assert csr_after[rel]["delta_count"] == csr_before[rel]["delta_count"]

    state_after = tracker.to_state_dict() if not tracker.staged_event_count else None
    assert state_after is None  # staged events preserved for caller inspection
    tracker.clear_staged_batch()
    state_clean = tracker.to_state_dict()
    assert state_clean["last_committed_time"] == state_before["last_committed_time"]
    for rel_key in ("R1", "R2", "R3"):
        np.testing.assert_array_equal(
            state_clean["edge_history"]["stores"][rel_key]["count"],
            state_before["edge_history"]["stores"][rel_key]["count"],
        )
        np.testing.assert_array_equal(
            state_clean["edge_history"]["stores"][rel_key]["last_seen"],
            state_before["edge_history"]["stores"][rel_key]["last_seen"],
        )


def test_compaction_allocation_failure_injection_preserves_live_csr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MemoryError during 4th relation CSR build leaves all 6 live relations completely intact."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    tracker.stage_event(20.0, "U1", "H1", "H2")
    tracker.commit_timestamp_batch(20.0)

    before = _snapshot_csr_refs_and_values(tracker.edge_history)
    count_before = tracker.edge_history.compaction_count

    orig_build = tracker.edge_history._build_compacted_csr_for_relation
    calls = 0

    def _oom_on_fourth(view: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 4:
            raise MemoryError("Simulated OOM during relation 4 CSR allocation")
        return orig_build(view)

    monkeypatch.setattr(tracker.edge_history, "_build_compacted_csr_for_relation", _oom_on_fourth)
    with pytest.raises(MemoryError, match="relation 4 CSR allocation"):
        tracker.compact_history()
    monkeypatch.undo()

    after = _snapshot_csr_refs_and_values(tracker.edge_history)
    assert tracker.edge_history.compaction_count == count_before
    for rel in ALL_RELATIONS:
        assert after[rel]["indptr_id"] == before[rel]["indptr_id"]
        assert after[rel]["nbr_id"] == before[rel]["nbr_id"]
        assert after[rel]["slot_id"] == before[rel]["slot_id"]
        assert after[rel]["delta_nbrs"] == before[rel]["delta_nbrs"]
        assert after[rel]["delta_slots"] == before[rel]["delta_slots"]
        assert after[rel]["delta_count"] == before[rel]["delta_count"]

    # Recovery: retry compaction cleanly once memory pressure clears
    assert tracker.compact_history() == 6
    assert tracker.edge_history.compaction_count == count_before + 1
    assert tracker.edge_history.get_csr_stats()["total_delta_edges"] == 0


def test_interrupted_compaction_keyboard_interrupt_preserves_live_csr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyboardInterrupt mid-compaction leaves all 6 live CSRs and deltas valid."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.stage_event(10.0, "U1", "H2", "H3")
    tracker.commit_timestamp_batch(10.0)

    before = _snapshot_csr_refs_and_values(tracker.edge_history)

    def _interrupt_validation(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt("Simulated SIGINT right before atomic CSR swap")

    monkeypatch.setattr(tracker.edge_history, "_validate_staged_csr_bundle", _interrupt_validation)
    with pytest.raises(KeyboardInterrupt, match="SIGINT"):
        tracker.compact_history()
    monkeypatch.undo()

    after = _snapshot_csr_refs_and_values(tracker.edge_history)
    assert tracker.edge_history.compaction_count == 0
    for rel in ALL_RELATIONS:
        assert after[rel]["indptr_id"] == before[rel]["indptr_id"]
        assert after[rel]["delta_nbrs"] == before[rel]["delta_nbrs"]
        assert after[rel]["delta_count"] == before[rel]["delta_count"]


def test_repeated_compaction_idempotence() -> None:
    """Calling compact_history() repeatedly is a no-op with bitwise-identical Tier 1 CSRs."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.stage_event(10.0, "U0", "H0", "H2")
    tracker.commit_timestamp_batch(10.0)

    assert tracker.compact_history() == 10
    snap1 = _snapshot_csr_refs_and_values(tracker.edge_history)

    assert tracker.compact_history() == 0
    assert tracker.edge_history.maybe_compact(min_delta_threshold=1) is False
    snap2 = _snapshot_csr_refs_and_values(tracker.edge_history)
    assert tracker.edge_history.compaction_count == 1
    for rel in ALL_RELATIONS:
        assert snap2[rel]["indptr_id"] == snap1[rel]["indptr_id"]
        assert snap2[rel]["nbr_id"] == snap1[rel]["nbr_id"]
        assert snap2[rel]["slot_id"] == snap1[rel]["slot_id"]


def test_to_state_dict_pure_read_only_no_compaction_or_mutation() -> None:
    """to_state_dict() must remain pure read-only and never compact or mutate live deltas/CSR."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10.0, "U0", "H0", "H1")
    tracker.commit_timestamp_batch(10.0)
    tracker.compact_history()

    tracker.stage_event(20.0, "U1", "H1", "H2")
    tracker.commit_timestamp_batch(20.0)

    before = _snapshot_csr_refs_and_values(tracker.edge_history)
    comp_before = tracker.edge_history.compaction_count
    assert tracker.edge_history.get_csr_stats()["total_delta_edges"] == 6

    serialized = tracker.to_state_dict()
    hist_only = tracker.edge_history.to_state_dict()

    after = _snapshot_csr_refs_and_values(tracker.edge_history)
    assert tracker.edge_history.compaction_count == comp_before
    assert tracker.edge_history.get_csr_stats()["total_delta_edges"] == 6
    for rel in ALL_RELATIONS:
        assert after[rel]["indptr_id"] == before[rel]["indptr_id"]
        assert after[rel]["nbr_id"] == before[rel]["nbr_id"]
        assert after[rel]["slot_id"] == before[rel]["slot_id"]
        assert after[rel]["delta_nbrs"] == before[rel]["delta_nbrs"]
        assert after[rel]["delta_slots"] == before[rel]["delta_slots"]
        assert after[rel]["delta_count"] == before[rel]["delta_count"]

    # Mutating arrays inside the returned dict cannot mutate live stores
    serialized["edge_history"]["stores"]["R1"]["count"][:] = 99999
    assert int(tracker.edge_history._stores[REL_R1].count[0]) == 1
    assert hist_only["stores"]["R1"]["size"] == 2


def test_state_dict_roundtrip_reconstructs_compacted_csr_and_parity() -> None:
    """from_state_dict() rebuilds compacted Tier 1 CSR slabs matching pre-save behavior."""
    orig = TemporalGraphTracker(compact_mode=True)
    for t, evs in (
        (10.0, [("U0", "H0", "H1"), ("U1", "H1", "H2")]),
        (20.0, [("U0", "H0", "H1"), ("U2", "H2", "H0")]),
    ):
        for u, s, d in evs:
            orig.stage_event(t, u, s, d)
        orig.commit_timestamp_batch(t)
        if t == 10.0:
            orig.compact_history()  # Save with mixed Tier 1 + Tier 2 state!

    restored = TemporalGraphTracker.from_state_dict(orig.to_state_dict())
    stats_r = restored.edge_history.get_csr_stats()
    assert stats_r["total_delta_edges"] == 0
    assert stats_r["total_base_edges"] == (
        orig.edge_history.get_csr_stats()["total_base_edges"]
        + orig.edge_history.get_csr_stats()["total_delta_edges"]
    )

    for rel in ALL_RELATIONS:
        for nid in range(max(orig.indexer.num_users, orig.indexer.num_hosts)):
            assert sorted(restored.edge_history.iter_neighbor_ids(rel, nid)) == sorted(
                orig.edge_history.iter_neighbor_ids(rel, nid)
            )

    u0 = orig.indexer.lookup_user("U0")
    h0 = orig.indexer.lookup_host("H0")
    assert u0 is not None and h0 is not None
    assert restored.get_host_distinct_hosts_contacted(h0) == orig.get_host_distinct_hosts_contacted(
        h0
    )

    s1 = HeteroNeighborSampler(fanout=[15, 10], seed=42)
    s2 = HeteroNeighborSampler(fanout=[15, 10], seed=42)
    seeds = {NODE_USER: torch.tensor([u0]), NODE_HOST: torch.tensor([h0])}
    sub1 = s1.sample_causal_neighborhood(None, seeds, query_time=30.0, tracker=orig)
    sub2 = s2.sample_causal_neighborhood(None, seeds, query_time=30.0, tracker=restored)
    for rel in ALL_RELATIONS:
        assert torch.equal(
            sub1.subgraph_data[rel].edge_index, sub2.subgraph_data[rel].edge_index
        )
        assert torch.allclose(
            sub1.subgraph_data[rel].edge_attr, sub2.subgraph_data[rel].edge_attr
        )


def test_compact_vs_legacy_as_of_and_active_edges_equivalence() -> None:
    """AsOfEdgeHistory compact_monotonic=True matches legacy queries & enforces causality."""
    leg = AsOfEdgeHistory(compact_monotonic=False)
    cmp_h = AsOfEdgeHistory(compact_monotonic=True)

    ops = [
        (REL_R1, 0, 1, 10.0),
        (REL_R2, 0, 0, 10.0),
        (REL_R3, 0, 1, 10.0),
        (REL_R1, 0, 1, 20.0),
        (REL_R1, 1, 2, 25.0),
        (REL_R3, 2, 1, 30.0),
    ]
    for rel, u, v, ts in ops:
        leg.record_occurrence(rel, u, v, ts)
        cmp_h.record_occurrence(rel, u, v, ts)
    cmp_h.compact()
    cmp_h.record_occurrence(REL_R1, 2, 3, 40.0)
    leg.record_occurrence(REL_R1, 2, 3, 40.0)

    q_time = 50.0
    for rel in FORWARD_RELATIONS:
        leg_edges, leg_attrs = leg.get_active_edges_as_of(rel, q_time)
        cmp_edges, cmp_attrs = cmp_h.get_active_edges_as_of(rel, q_time)
        assert cmp_edges == leg_edges
        assert len(cmp_attrs) == len(leg_attrs)
        for ca, la in zip(cmp_attrs, leg_attrs, strict=True):
            assert ca[0] == la[0]
            assert math.isclose(ca[1], la[1], rel_tol=1e-9)
            assert math.isclose(ca[2], la[2], rel_tol=1e-9)
            assert math.isclose(ca[3], la[3], rel_tol=1e-9)

        for u in range(4):
            for v in range(4):
                assert cmp_h.get_as_of(rel, u, v, q_time) == pytest.approx(
                    leg.get_as_of(rel, u, v, q_time)
                )

    with pytest.raises(ValueError, match="retroactive query"):
        cmp_h.get_as_of(REL_R1, 0, 1, 40.0)
    with pytest.raises(ValueError, match="retroactive query"):
        cmp_h.get_active_edges_as_of(REL_R1, 35.0)


def test_get_host_distinct_hosts_contacted_equivalence_across_tiers() -> None:
    """get_host_distinct_hosts_contacted() matches legacy across bidirectional, self, Tier 1/2."""
    leg = TemporalGraphTracker(compact_mode=False)
    cmp_t = TemporalGraphTracker(compact_mode=True)

    # Bidirectional H0<->H1, incoming H2->H0, outgoing H0->H3, self-loop H4->H4
    events = [
        (10.0, [("U0", "H0", "H1"), ("U1", "H1", "H0"), ("U2", "H2", "H0")]),
        (20.0, [("U3", "H0", "H3"), ("U4", "H4", "H4")]),
    ]
    for ts, evs in events:
        for u, s, d in evs:
            leg.stage_event(ts, u, s, d)
            cmp_t.stage_event(ts, u, s, d)
        leg.commit_timestamp_batch(ts)
        cmp_t.commit_timestamp_batch(ts)
        if ts == 10.0:
            cmp_t.compact_history()  # Split across Tier 1 (t=10) and Tier 2 (t=20)

    # Before final compaction (mixed Tier 1 + Tier 2)
    for host_name in ("H0", "H1", "H2", "H3", "H4"):
        hid_leg = leg.indexer.lookup_host(host_name)
        hid_cmp = cmp_t.indexer.lookup_host(host_name)
        assert hid_leg == hid_cmp and hid_cmp is not None
        assert cmp_t.get_host_distinct_hosts_contacted(hid_cmp) == (
            leg.get_host_distinct_hosts_contacted(hid_leg)
        )
    assert cmp_t.get_host_distinct_hosts_contacted(-1) == 0.0
    assert cmp_t.get_host_distinct_hosts_contacted(99999) == 0.0

    # After full compaction
    cmp_t.compact_history()
    for host_name in ("H0", "H1", "H2", "H3", "H4"):
        hid = cmp_t.indexer.lookup_host(host_name)
        assert hid is not None
        assert cmp_t.get_host_distinct_hosts_contacted(hid) == (
            leg.get_host_distinct_hosts_contacted(hid)
        )


def test_legacy_non_compact_retroactive_queries_preserved() -> None:
    """compact_monotonic=False continues answering retroactive queries without CSR restrictions."""
    hist = AsOfEdgeHistory(compact_monotonic=False)
    hist.record_occurrence(REL_R1, 1, 2, 100.0)
    hist.record_occurrence(REL_R1, 1, 2, 200.0)
    hist.record_occurrence(REL_R1, 1, 2, 300.0)

    assert hist.max_recorded_time == 300.0
    assert hist.get_as_of(REL_R1, 1, 2, 100.0) == COLD_START_ATTRIBUTES
    assert hist.get_as_of(REL_R1, 1, 2, 150.0)[:3] == (1, 100.0, 100.0)
    assert hist.get_as_of(REL_R1, 1, 2, 250.0)[:3] == (2, 100.0, 200.0)
    edges_150, attrs_150 = hist.get_active_edges_as_of(REL_R1, 150.0)
    assert edges_150 == [(1, 2)]
    assert attrs_150[0][0] == 1
