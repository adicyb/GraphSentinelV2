"""Phase 6.2.11 Regression & Differential Tests: Incremental Tier 2B SoA + Tier 2A Sealing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from graphsentinel.graph.edge_history import DEFAULT_SEAL_THRESHOLD
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    SubgraphSizeLimitError,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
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
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine


def _assert_subgraphs_identical(a: CausalNeighborSubgraph, b: CausalNeighborSubgraph) -> None:
    assert a.batch_size == b.batch_size
    for ntype in (NODE_USER, NODE_HOST):
        assert torch.equal(a.subgraph_data[ntype].node_id, b.subgraph_data[ntype].node_id)
        assert torch.equal(a.subgraph_data[ntype].x, b.subgraph_data[ntype].x)
        assert torch.equal(a.seed_node_dict[ntype], b.seed_node_dict[ntype])
    for rel in ALL_RELATIONS:
        assert torch.equal(a.subgraph_data[rel].edge_index, b.subgraph_data[rel].edge_index)
        assert torch.allclose(
            a.subgraph_data[rel].edge_attr,
            b.subgraph_data[rel].edge_attr,
            atol=1e-6,
        )


def test_single_and_multi_edge_append_recurrence_and_six_rel_isolation() -> None:
    """Single/multi-edge commits, recurrences, forward/reverse parity, and 6-rel isolation hold."""
    legacy = TemporalGraphTracker(compact_mode=False)
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000, seal_threshold=4096)

    # Single edge at t=1.0
    for obj in (legacy, tr):
        obj.stage_event(1.0, "U0", "H0", "H1")
        obj.commit_timestamp_batch(1.0)

    stats = tr.edge_history.get_csr_stats()
    assert stats["total_base_edges"] == 0
    assert stats["total_tail_edges"] == 6
    assert stats["total_delta_edges"] == 6
    assert stats["seal_count"] == 0

    # Same-timestamp multi-edge + repeated occurrence at t=2.0
    for obj in (legacy, tr):
        obj.stage_event(2.0, "U0", "H0", "H1")  # repeated
        obj.stage_event(2.0, "U0", "H2", "H3")
        obj.stage_event(2.0, "U1", "H0", "H3")
        obj.commit_timestamp_batch(2.0)

    # Recurrence attributes match legacy exactly
    assert tr.edge_history.get_as_of(REL_R1, 0, 1, 3.0)[:3] == (2, 1.0, 2.0)
    assert tr.edge_history.get_as_of(REL_R1, 0, 1, 3.0) == pytest.approx(
        legacy.edge_history.get_as_of(REL_R1, 0, 1, 3.0)
    )

    # Forward / reverse exact degree & insertion-order consistency across all 6 relations
    for rel in ALL_RELATIONS:
        rev_count = sum(
            tr.edge_history.get_neighbor_degree(rel, n)
            for n in range(max(tr.indexer.num_users, tr.indexer.num_hosts))
        )
        view = tr.edge_history._csr[rel]
        assert view.delta_count == rev_count

    for n in range(max(tr.indexer.num_users, tr.indexer.num_hosts)):
        for rel in (REL_R1, REL_R2, REL_R3, REL_R1_REV, REL_R2_REV, REL_R3_REV):
            nbrs_csr = list(tr.edge_history.iter_neighbor_ids(rel, n))
            assert len(nbrs_csr) == tr.edge_history.get_neighbor_degree(rel, n)
            if rel in (REL_R1, REL_R2, REL_R3):
                assert sorted(nbrs_csr) == [
                    p[1]
                    for p in legacy.edge_history.get_active_edges_as_of(rel, 5.0)[0]
                    if p[0] == n
                ]


def test_staged_and_mid_transaction_updates_stay_invisible() -> None:
    """Staged tracker events and mid-transaction Tier 2B appends are invisible to readers."""
    tr = TemporalGraphTracker(compact_mode=True)
    tr.stage_event(10.0, "U0", "H0", "H1")
    tr.commit_timestamp_batch(10.0)

    # Staged timestamp t=20.0 (uncommitted)
    tr.stage_event(20.0, "U0", "H0", "H2")
    assert tr.edge_history.get_neighbor_degree(REL_R1, 0) == 1
    assert tr.edge_history._csr[REL_R1].committed_tail_len == 1

    # Also test direct mid-transaction append on edge_history before commit_transaction()
    eh = tr.edge_history
    eh.begin_transaction()
    eh.record_occurrence_compact(REL_R1, 0, 99, 15.0)
    assert eh.get_neighbor_degree(REL_R1, 0) == 1
    _, _, d_nbr, _ = eh.get_neighbor_slices(REL_R1, 0)
    assert d_nbr == [1]
    bufs, _ = eh.get_csr_relation_buffers()
    # committed_tail_len stays 1 in buffer tuple (index 12) while tail_len is 2
    assert bufs[0][12] == 1
    eh.rollback_compact_occurrence(REL_R1, 0, 99, eh._csr[REL_R1].tail_len - 1, True, 0, -1.0, -1.0)
    eh._stores[REL_R1].size = 1
    eh.end_transaction()

    assert eh.get_neighbor_degree(REL_R1, 0) == 1
    s = HeteroNeighborSampler(fanout=[15, 10], seed=42, use_native=True)
    sub = s.sample_causal_neighborhood(
        full_graph=None,
        tracker=tr,
        seed_nodes={NODE_USER: torch.tensor([0]), NODE_HOST: torch.empty(0, dtype=torch.long)},
        query_time=20.0,
    )
    assert sub.subgraph_data[REL_R1].edge_index.size(1) == 1


def test_rollback_before_and_after_sealing_and_exact_boundary() -> None:
    """Verify exact M-boundary sealing, insertion order preservation, and pre/post-seal rollback."""
    assert DEFAULT_SEAL_THRESHOLD == 4096

    # Small custom seal threshold=12 (2 events = 12 directed delta edges -> seal on 2nd event)
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=10_000, seal_threshold=12)

    tr.stage_event(1.0, "U0", "H0", "H1")
    tr.commit_timestamp_batch(1.0)
    u0 = tr.indexer.lookup_user("U0")
    h1 = tr.indexer.lookup_host("H1")
    assert u0 is not None and h1 is not None
    assert tr.edge_history.get_csr_stats()["total_tail_edges"] == 6
    assert tr.edge_history.seal_count == 0

    # Rollback right BEFORE seal threshold would have been crossed (distinct H2/H3 = 6 edges)
    tr.stage_event(2.0, "U0", "H2", "H3")

    orig_rec = tr.edge_history.record_occurrence_compact
    calls = 0

    def _boom(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated mid-commit crash before seal")
        return orig_rec(*args, **kwargs)

    tr.edge_history.record_occurrence_compact = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="mid-commit crash"):
        tr.commit_timestamp_batch(2.0)
    tr.edge_history.record_occurrence_compact = orig_rec  # type: ignore[method-assign]

    # Pre-seal tail state preserved cleanly at 6 committed edges
    assert tr.edge_history.seal_count == 0
    assert tr.edge_history.get_csr_stats()["total_tail_edges"] == 6
    assert list(tr.edge_history.iter_neighbor_ids(REL_R1, u0)) == [h1]

    # Retry event #2 at t=2.0 -> hits exact 12 == seal_threshold -> seals atomically into Tier 2A
    tr.commit_timestamp_batch(2.0)
    h3 = tr.indexer.lookup_host("H3")
    assert h3 is not None
    st = tr.edge_history.get_csr_stats()
    assert st["seal_count"] == 1
    assert st["total_tail_edges"] == 0
    assert st["total_sealed_edges"] == 12
    assert list(tr.edge_history.iter_neighbor_ids(REL_R1, u0)) == [h1, h3]

    # Append 3rd edge into fresh Tier 2B tail after seal, verify insertion order
    tr.stage_event(4.0, "U0", "H4", "H5")
    tr.commit_timestamp_batch(4.0)
    h5 = tr.indexer.lookup_host("H5")
    assert h5 is not None
    assert list(tr.edge_history.iter_neighbor_ids(REL_R1, u0)) == [h1, h3, h5]

    # Rollback immediately AFTER seal preserves Tier 2A + pre-tx Tier 2B
    tr.stage_event(5.0, "U0", "H98", "H99")
    tr.edge_history.record_occurrence_compact = _boom  # type: ignore[method-assign]
    calls = 0
    with pytest.raises(RuntimeError, match="mid-commit crash"):
        tr.commit_timestamp_batch(5.0)
    tr.edge_history.record_occurrence_compact = orig_rec  # type: ignore[method-assign]
    assert list(tr.edge_history.iter_neighbor_ids(REL_R1, u0)) == [h1, h3, h5]
    assert tr.edge_history.seal_count == 1
    assert tr.edge_history.get_csr_stats()["total_tail_edges"] == 6

    # Seal inside active transaction must raise
    tr.edge_history.begin_transaction()
    with pytest.raises(RuntimeError, match="staged timestamp transaction"):
        tr.edge_history.seal_deltas()
    tr.edge_history.end_transaction()


def test_default_4096_seal_boundary_and_multiple_seals() -> None:
    """Verify exact DEFAULT_SEAL_THRESHOLD=4096 boundary across multiple seals and compaction."""
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000)
    # Each unique (u, s, d) adds 6 directed delta edges: 682*6 = 4092 < 4096; 683*6 = 4098.
    for i in range(682):
        tr.stage_event(float(i + 1), f"U{i % 20}", f"HS{i}", f"HD{i}")
        tr.commit_timestamp_batch(float(i + 1))

    st_before = tr.edge_history.get_csr_stats()
    assert st_before["total_tail_edges"] == 4092
    assert st_before["seal_count"] == 0

    tr.stage_event(1000.0, "U0", "HS682", "HD682")
    tr.commit_timestamp_batch(1000.0)
    st_after = tr.edge_history.get_csr_stats()
    assert st_after["seal_count"] == 1
    assert st_after["total_tail_edges"] == 0
    assert st_after["total_sealed_edges"] == 4098

    # Compact with nonempty Tier 2A + nonempty Tier 2B
    tr.stage_event(1001.0, "U0", "HS683", "HD683")
    tr.commit_timestamp_batch(1001.0)
    assert tr.edge_history.get_csr_stats()["total_tail_edges"] == 6
    compacted = tr.compact_history()
    assert compacted == 4104
    st_comp = tr.edge_history.get_csr_stats()
    assert st_comp["total_base_edges"] == 4104
    assert st_comp["total_sealed_edges"] == 0
    assert st_comp["total_tail_edges"] == 0
    assert st_comp["total_delta_edges"] == 0


def test_failed_seal_atomicity_preserves_live_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """MemoryError during Tier 2A sealing preserves all 6 live Tier 2A/2B structures cleanly."""
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000, seal_threshold=100)
    for t_step in range(1, 5):
        tr.stage_event(float(t_step), f"U{t_step}", f"H{t_step}", f"H{t_step + 10}")
        tr.commit_timestamp_batch(float(t_step))

    before_stats = tr.edge_history.get_csr_stats()
    orig_build = tr.edge_history._build_sealed_csr_for_relation
    calls = 0

    def _oom_third(view: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise MemoryError("Simulated OOM during Tier 2A seal")
        return orig_build(view)

    monkeypatch.setattr(tr.edge_history, "_build_sealed_csr_for_relation", _oom_third)
    with pytest.raises(MemoryError, match="Tier 2A seal"):
        tr.edge_history.seal_deltas()
    monkeypatch.undo()

    assert tr.edge_history.seal_count == 0
    assert tr.edge_history.get_csr_stats() == before_stats
    # Recovery succeeds once OOM clears
    assert tr.edge_history.seal_deltas() == 24
    assert tr.edge_history.seal_count == 1
    assert tr.edge_history.get_csr_stats()["total_sealed_edges"] == 24
    assert tr.edge_history.get_csr_stats()["total_tail_edges"] == 0


def test_save_restore_with_nonempty_tier2a_and_tier2b() -> None:
    """to_state_dict() is pure read-only with Tier 2A+2B; from_state_dict() restores equivalence."""
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000, seal_threshold=12)
    for t, (u, s, d) in (
        (1.0, ("U0", "H0", "H1")),
        (2.0, ("U0", "H1", "H2")),
        (3.0, ("U1", "H2", "H0")),
    ):
        tr.stage_event(t, u, s, d)
        tr.commit_timestamp_batch(t)

    stats_before = tr.edge_history.get_csr_stats()
    assert stats_before["total_sealed_edges"] == 12
    assert stats_before["total_tail_edges"] == 6

    state = tr.to_state_dict()
    assert tr.edge_history.get_csr_stats() == stats_before  # pure read-only!

    restored = TemporalGraphTracker.from_state_dict(state)
    for rel in ALL_RELATIONS:
        assert list(restored.edge_history.iter_neighbor_ids(rel, 0)) == sorted(
            tr.edge_history.iter_neighbor_ids(rel, 0)
        )


def test_native_legacy_parity_and_cpp_csr_determinism_across_all_three_tiers() -> None:
    """Tier 1 + Tier 2A + Tier 2B match contiguous CSR, Python fallback, and OpenMP determinism."""
    tr = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000, seal_threshold=60)
    tr_ref = TemporalGraphTracker(compact_mode=True, compaction_threshold=100_000, seal_threshold=1)
    rng = np.random.default_rng(17)
    for t_step in range(1, 35):
        for _ in range(12):
            u = f"U{int(rng.integers(0, 15))}"
            s = f"H{int(rng.integers(0, 12))}"
            d = f"H{int(rng.integers(0, 12))}"
            tr.stage_event(float(t_step), u, s, d)
            tr_ref.stage_event(float(t_step), u, s, d)
        tr.commit_timestamp_batch(float(t_step))
        tr_ref.commit_timestamp_batch(float(t_step))
        if t_step == 12:
            tr.compact_history()  # Populates Tier 1 base
            tr_ref.compact_history()

    # Also test hub fallback > 4*k across all 3 tiers on H_HUB
    for i in range(70):
        t_cur = float(40 + i)
        tr.stage_event(t_cur, f"U_HUB_{i}", "H_SRC", "H_HUB")
        tr_ref.stage_event(t_cur, f"U_HUB_{i}", "H_SRC", "H_HUB")
        tr.commit_timestamp_batch(t_cur)
        tr_ref.commit_timestamp_batch(t_cur)
        if i == 30:
            tr.compact_history()
            tr_ref.compact_history()
        elif i == 55:
            tr.edge_history.seal_deltas()

    st = tr.edge_history.get_csr_stats()
    assert st["total_base_edges"] > 0
    assert st["total_sealed_edges"] > 0
    assert st["total_tail_edges"] > 0
    assert tr_ref.edge_history.get_csr_stats()["total_tail_edges"] == 0

    seeds = {
        NODE_USER: torch.tensor([0, 1, 2, 3], dtype=torch.long),
        NODE_HOST: torch.tensor(
            [0, 1, tr.indexer.lookup_host("H_HUB")],  # type: ignore[list-item]
            dtype=torch.long,
        ),
    }

    s_py = HeteroNeighborSampler(
        fanout=[8, 5], seed=2026, rng_backend="torch_legacy", use_native=False
    )
    s_nat = HeteroNeighborSampler(
        fanout=[8, 5], seed=2026, rng_backend="torch_legacy", use_native=True
    )
    s_ref_nat = HeteroNeighborSampler(
        fanout=[8, 5], seed=2026, rng_backend="torch_legacy", use_native=True
    )
    for sp in (s_py, s_nat, s_ref_nat):
        sp.begin_epoch(0)

    out_py = s_py.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=200.0
    )
    out_nat = s_nat.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=200.0
    )
    out_ref_nat = s_ref_nat.sample_causal_neighborhood(
        full_graph=None, tracker=tr_ref, seed_nodes=seeds, query_time=200.0
    )
    _assert_subgraphs_identical(out_py, out_nat)
    _assert_subgraphs_identical(out_nat, out_ref_nat)
    assert torch.equal(s_py.get_rng_state()["state"], s_nat.get_rng_state()["state"])
    assert torch.equal(s_ref_nat.get_rng_state()["state"], s_nat.get_rng_state()["state"])
    assert s_py.metrics.neighbors_examined_count == s_nat.metrics.neighbors_examined_count
    assert s_py.metrics.rejection_fallback_count == s_nat.metrics.rejection_fallback_count

    # cpp_csr OpenMP vs serial vs pure-Python fallback vs contiguous CSR reference
    s_omp = HeteroNeighborSampler(
        fanout=[8, 5],
        seed=2026,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=True,
        omp_min_frontier=1,
    )
    s_ser = HeteroNeighborSampler(
        fanout=[8, 5],
        seed=2026,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=True,
        omp_min_frontier=100_000,
    )
    s_cpp_py = HeteroNeighborSampler(
        fanout=[8, 5],
        seed=2026,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=False,
    )
    s_ref_cpp = HeteroNeighborSampler(
        fanout=[8, 5],
        seed=2026,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=True,
        omp_min_frontier=1,
    )
    for sp in (s_omp, s_ser, s_cpp_py, s_ref_cpp):
        sp.begin_epoch(0)

    o_omp = s_omp.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=200.0
    )
    o_ser = s_ser.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=200.0
    )
    o_cpy = s_cpp_py.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=200.0
    )
    o_ref_cpp = s_ref_cpp.sample_causal_neighborhood(
        full_graph=None, tracker=tr_ref, seed_nodes=seeds, query_time=200.0
    )
    _assert_subgraphs_identical(o_omp, o_ser)
    _assert_subgraphs_identical(o_omp, o_cpy)
    _assert_subgraphs_identical(o_omp, o_ref_cpp)


def test_causality_cold_start_oversized_and_same_backend_resume(tmp_path: Path) -> None:
    """Verify strict causality, cold-start nodes, oversized error, and v1.4 checkpoint resume."""
    tr = TemporalGraphTracker(compact_mode=True, seal_threshold=12)
    for t_i in range(1, 10):
        tr.stage_event(float(t_i), f"U{t_i % 3}", f"H{t_i % 4}", f"H{(t_i + 1) % 5}")
        tr.commit_timestamp_batch(float(t_i))

    s = HeteroNeighborSampler(fanout=[6, 4], seed=42, rng_backend="torch_legacy", use_native=True)

    # Causality rejection
    with pytest.raises(ValueError, match="Temporal causality violation"):
        s.sample_causal_neighborhood(
            full_graph=None,
            tracker=tr,
            seed_nodes={NODE_USER: torch.tensor([0]), NODE_HOST: torch.empty(0, dtype=torch.long)},
            query_time=9.0,
        )

    # Cold-start degree-0 entity retained in subgraph
    cold_sub = s.sample_causal_neighborhood(
        full_graph=None,
        tracker=tr,
        seed_nodes={NODE_USER: torch.tensor([9999]), NODE_HOST: torch.tensor([8888])},
        query_time=20.0,
    )
    assert 9999 in cold_sub.subgraph_data[NODE_USER].node_id.tolist()
    assert 8888 in cold_sub.subgraph_data[NODE_HOST].node_id.tolist()

    # Single-anchor oversized safety
    with pytest.raises(SubgraphSizeLimitError):
        list(
            sample_subbatches_with_midpoint_split(
                items=[0],
                sampler=s,
                build_seeds_fn=lambda _: {
                    NODE_USER: torch.tensor([0], dtype=torch.long),
                    NODE_HOST: torch.tensor([0, 1], dtype=torch.long),
                },
                query_time=20.0,
                tracker=tr,
                e_subbatch_target=2,
                emergency_max_edges=2,
            )
        )

    # Same-backend v1.4 checkpoint resume
    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "log"),
    )
    eng = GNNTrainingEngine(cfg, neighbor_sampler=s)
    ckpt = eng.create_checkpoint(epoch=1, best_metric_val=0.2, best_metric_name="recall_at_100")
    ckpt_path = eng.checkpoints.save(ckpt, filename="v14_delta_test.pt")

    s_res = HeteroNeighborSampler(
        fanout=[6, 4], seed=999, rng_backend="torch_legacy", use_native=True
    )
    cfg_res = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpt_r"),
        log_dir=str(tmp_path / "log_r"),
        resume_checkpoint_path=str(ckpt_path),
    )
    GNNTrainingEngine(cfg_res, neighbor_sampler=s_res)
    seeds = {NODE_USER: torch.tensor([0, 1]), NODE_HOST: torch.tensor([0, 1])}
    _assert_subgraphs_identical(
        s.sample_causal_neighborhood(
            full_graph=None, tracker=tr, seed_nodes=seeds, query_time=20.0
        ),
        s_res.sample_causal_neighborhood(
            full_graph=None, tracker=tr, seed_nodes=seeds, query_time=20.0
        ),
    )
