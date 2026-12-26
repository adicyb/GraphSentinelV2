"""Phase 6.2.8 CPU temporal sampling optimization differential, statistical, and safety tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    SubgraphSizeLimitError,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER, REL_R1
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine


def _assert_subgraphs_identical(a: CausalNeighborSubgraph, b: CausalNeighborSubgraph) -> None:
    assert a.batch_size == b.batch_size
    assert a.query_time == b.query_time
    assert a.fanout == b.fanout
    for nt in (NODE_USER, NODE_HOST):
        assert torch.equal(a.subgraph_data[nt].node_id, b.subgraph_data[nt].node_id)
        assert torch.allclose(a.subgraph_data[nt].x, b.subgraph_data[nt].x, atol=0.0, rtol=0.0)
        assert torch.equal(a.seed_node_dict[nt], b.seed_node_dict[nt])
    for rel in ALL_RELATIONS:
        assert torch.equal(a.subgraph_data[rel].edge_index, b.subgraph_data[rel].edge_index)
        assert torch.allclose(
            a.subgraph_data[rel].edge_attr, b.subgraph_data[rel].edge_attr, atol=0.0, rtol=0.0
        )


def _build_tracker(kind: str, *, compact_after: bool = True) -> tuple[TemporalGraphTracker, float]:
    rng = np.random.default_rng(777)
    tr = TemporalGraphTracker(compact_mode=True)
    if kind == "sparse":
        n_u, n_h, n_e = 120, 90, 220
        hot = False
    elif kind == "dense":
        n_u, n_h, n_e = 25, 20, 450
        hot = False
    elif kind == "skewed":
        n_u, n_h, n_e = 80, 60, 700
        hot = True
    else:
        raise ValueError(kind)

    for step in range(n_e):
        t = float(10 + (step // 15))
        if hot and rng.random() < 0.65:
            u = f"U{int(rng.integers(0, 4))}"
            s = f"H{int(rng.integers(0, 4))}"
            d = f"H{int(rng.integers(0, 4))}"
        else:
            u = f"U{int(rng.integers(0, n_u))}"
            s = f"H{int(rng.integers(0, n_h))}"
            d = f"H{int(rng.integers(0, n_h))}"
        tr.stage_event(t=t, user=u, src_host=s, dst_host=d)
        if step % 15 == 14:
            tr.commit_timestamp_batch(t)
    if tr.staged_event_count > 0:
        tr.commit_timestamp_batch()
    if compact_after:
        tr.compact_history()
    return tr, float(10 + (n_e // 15) + 5)


@pytest.mark.parametrize("kind", ["sparse", "dense", "skewed"])
@pytest.mark.parametrize("compact_after", [True, False])
def test_native_vs_python_exact_bit_parity_across_topologies(
    kind: str, compact_after: bool
) -> None:
    """Native C++ torch_legacy kernel matches pure-Python baseline bit-for-bit."""
    tr, qt = _build_tracker(kind, compact_after=compact_after)

    items = list(range(16))

    def build_seeds(sub: Any) -> dict[str, torch.Tensor]:
        return {
            NODE_USER: torch.tensor([i % 10 for i in sub], dtype=torch.long),
            NODE_HOST: torch.tensor([(i * 2) % 10 for i in sub], dtype=torch.long),
        }

    s_py = HeteroNeighborSampler(fanout=[6, 4], seed=42, use_native=False)
    s_nat = HeteroNeighborSampler(fanout=[6, 4], seed=42, use_native=True)
    s_py.begin_epoch(3)
    s_nat.begin_epoch(3)

    out_py = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_py,
            build_seeds_fn=build_seeds,
            query_time=qt,
            tracker=tr,
            e_subbatch_target=180,
            chunk_index=1,
        )
    )
    out_nat = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_nat,
            build_seeds_fn=build_seeds,
            query_time=qt,
            tracker=tr,
            e_subbatch_target=180,
            chunk_index=1,
        )
    )
    assert len(out_py) == len(out_nat) and len(out_py) >= 1
    for (it_py, sg_py), (it_nat, sg_nat) in zip(out_py, out_nat, strict=True):
        assert list(it_py) == list(it_nat)
        _assert_subgraphs_identical(sg_py, sg_nat)

    assert s_py.metrics.subbatch_split_events == s_nat.metrics.subbatch_split_events
    assert (
        s_py.metrics.rejected_preflight_probes_count
        == s_nat.metrics.rejected_preflight_probes_count
    )

    # Also verify standalone sample_causal_neighborhood bit-for-bit + exact RNG state advance
    standalone_seeds = {
        NODE_USER: torch.tensor([0, 1, 2], dtype=torch.long),
        NODE_HOST: torch.tensor([0, 1, 2], dtype=torch.long),
    }
    s_py.reset_metrics()
    s_nat.reset_metrics()
    res_py = s_py.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=standalone_seeds, query_time=qt
    )
    res_nat = s_nat.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=standalone_seeds, query_time=qt
    )
    _assert_subgraphs_identical(res_py, res_nat)
    assert s_py.metrics.neighbors_examined_count == s_nat.metrics.neighbors_examined_count
    assert s_py.metrics.neighbors_selected_count == s_nat.metrics.neighbors_selected_count
    assert s_py.metrics.rejection_fallback_count == s_nat.metrics.rejection_fallback_count
    assert torch.equal(s_py.get_rng_state()["state"], s_nat.get_rng_state()["state"])


def test_native_uniform_fallback_and_visited_exclusion_parity() -> None:
    """High-degree hub triggering rejection fallback matches pure-Python bit-for-bit."""
    tr = TemporalGraphTracker(compact_mode=True)
    # Build star hub H0 contacted by 80 distinct users on R1_REV, plus U0->H0..H79 on R1
    for i in range(80):
        tr.stage_event(t=10.0, user=f"U{i}", src_host="HS0", dst_host="HTARGET")
    tr.commit_timestamp_batch(10.0)
    tr.compact_history()

    # Delta edges at t=20.0 (committed) and staged at t=25.0 (uncommitted, must stay invisible)
    for i in range(80, 90):
        tr.stage_event(t=20.0, user=f"U{i}", src_host="HS0", dst_host="HTARGET")
    tr.commit_timestamp_batch(20.0)
    for i in range(90, 95):
        tr.stage_event(t=25.0, user=f"U{i}", src_host="HS0", dst_host="HTARGET")

    seeds = {
        NODE_USER: torch.tensor([0, 1], dtype=torch.long),
        NODE_HOST: torch.tensor([tr.indexer.lookup_host("HTARGET")], dtype=torch.long),  # type: ignore[list-item]
    }
    s_py = HeteroNeighborSampler(fanout=[15, 10], seed=123, use_native=False)
    s_nat = HeteroNeighborSampler(fanout=[15, 10], seed=123, use_native=True)
    sub_py = s_py.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=25.0
    )
    sub_nat = s_nat.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=25.0
    )
    _assert_subgraphs_identical(sub_py, sub_nat)
    assert s_py.metrics.neighbors_examined_count == s_nat.metrics.neighbors_examined_count
    assert s_py.metrics.neighbors_selected_count == s_nat.metrics.neighbors_selected_count
    assert s_py.metrics.rejection_fallback_count == s_nat.metrics.rejection_fallback_count


def test_cpp_csr_openmp_determinism_and_python_fallback_parity() -> None:
    """cpp_csr (OpenMP parallel vs single-thread native vs Python fallback) is bit-identical."""
    tr, qt = _build_tracker("dense", compact_after=False)
    items = list(range(32))

    def build_seeds(sub: Any) -> dict[str, torch.Tensor]:
        return {
            NODE_USER: torch.tensor([i % 25 for i in sub], dtype=torch.long),
            NODE_HOST: torch.tensor([i % 20 for i in sub], dtype=torch.long),
        }

    s_omp = HeteroNeighborSampler(
        fanout=[8, 6],
        seed=99,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=True,
        omp_min_frontier=1,
    )
    s_serial = HeteroNeighborSampler(
        fanout=[8, 6],
        seed=99,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=True,
        omp_min_frontier=100_000,
    )
    s_py_fb = HeteroNeighborSampler(
        fanout=[8, 6],
        seed=99,
        rng_backend="cpp_csr",
        rng_algorithm="splitmix64",
        use_native=False,
    )

    for sampler in (s_omp, s_serial, s_py_fb):
        sampler.begin_epoch(5)

    out_omp = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_omp,
            build_seeds_fn=build_seeds,
            query_time=qt,
            tracker=tr,
            e_subbatch_target=90_000,
            chunk_index=0,
        )
    )
    out_serial = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_serial,
            build_seeds_fn=build_seeds,
            query_time=qt,
            tracker=tr,
            e_subbatch_target=90_000,
            chunk_index=0,
        )
    )
    out_py = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_py_fb,
            build_seeds_fn=build_seeds,
            query_time=qt,
            tracker=tr,
            e_subbatch_target=90_000,
            chunk_index=0,
        )
    )
    assert len(out_omp) == len(out_serial) == len(out_py) == 1
    _assert_subgraphs_identical(out_omp[0][1], out_serial[0][1])
    _assert_subgraphs_identical(out_omp[0][1], out_py[0][1])


@pytest.mark.parametrize(
    "backend_pair",
    [("torch_legacy", "torch_generator"), ("cpp_csr", "splitmix64")],
)
def test_conditional_uniform_distribution_statistics(backend_pair: tuple[str, str]) -> None:
    """Verify uniform inclusion probability across degree-30 hub without replacement."""
    backend, algo = backend_pair
    tr = TemporalGraphTracker(compact_mode=True)
    deg = 30
    fanout_k = 5
    for d_idx in range(deg):
        tr.stage_event(t=10.0, user="U0", src_host="HS0", dst_host=f"HD{d_idx:02d}")
    tr.commit_timestamp_batch(10.0)
    tr.compact_history()

    sampler = HeteroNeighborSampler(
        fanout=[fanout_k, 0],
        seed=2025,
        rng_backend=backend,
        rng_algorithm=algo,
        use_native=True,
    )
    u0 = tr.indexer.lookup_user("U0")
    assert u0 is not None
    seeds = {
        NODE_USER: torch.tensor([u0], dtype=torch.long),
        NODE_HOST: torch.empty(0, dtype=torch.long),
    }

    counts = np.zeros(deg, dtype=np.int64)
    n_trials = 2000
    for _ in range(n_trials):
        sub = sampler.sample_causal_neighborhood(
            full_graph=None, tracker=tr, seed_nodes=seeds, query_time=20.0
        )
        edge_idx = sub.subgraph_data[REL_R1].edge_index
        assert edge_idx.size(1) == fanout_k
        local_dsts = edge_idx[1].tolist()
        global_dsts = sub.subgraph_data[NODE_HOST].node_id[local_dsts].tolist()
        assert len(set(global_dsts)) == fanout_k
        for gid in global_dsts:
            name = tr.indexer.get_host_name(int(gid))
            if name.startswith("HD"):
                counts[int(name[2:])] += 1

    expected = n_trials * (fanout_k / deg)
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    # For df=29, critical chi2 at alpha=0.001 is ~58.3
    assert chi2 < 58.3, f"Non-uniform neighbor inclusion chi2={chi2:.2f} for {backend_pair}"


def test_causality_cold_start_rollback_and_oversized_safety() -> None:
    """Verify strict causality, cold-start survival, delta-cache rollback, and oversized errors."""
    tr = TemporalGraphTracker(compact_mode=True)
    tr.stage_event(t=10.0, user="U0", src_host="H0", dst_host="H1")
    tr.commit_timestamp_batch(10.0)
    tr.compact_history()

    # Stage and commit t=20.0 into delta cache, read once, then stage t=30.0 & abort/rollback!
    tr.stage_event(t=20.0, user="U0", src_host="H0", dst_host="H2")
    tr.commit_timestamp_batch(20.0)

    sampler = HeteroNeighborSampler(fanout=[15, 10], seed=42, use_native=True)
    u0 = tr.indexer.lookup_user("U0")
    assert u0 is not None
    _ = sampler.sample_causal_neighborhood(
        full_graph=None,
        tracker=tr,
        seed_nodes={NODE_USER: torch.tensor([u0]), NODE_HOST: torch.empty(0, dtype=torch.long)},
        query_time=25.0,
    )

    # Staged t=30.0 must be invisible and cleared cleanly upon rollback
    tr.stage_event(t=30.0, user="U0", src_host="H0", dst_host="H_ROLLED_BACK")
    assert tr.staged_event_count == 1
    tr.clear_staged_batch()
    assert tr.staged_event_count == 0

    # Querying at t <= last_committed_time (20.0) must fail strictly
    with pytest.raises(ValueError, match="Temporal causality violation"):
        sampler.sample_causal_neighborhood(
            full_graph=None,
            tracker=tr,
            seed_nodes={NODE_USER: torch.tensor([u0]), NODE_HOST: torch.empty(0, dtype=torch.long)},
            query_time=20.0,
        )

    # Unseen cold-start entity ID survives with zero edges without raising or dropping
    unseen_u = tr.indexer.intern_user("UNSEEN_COLD_USER")
    sub_cold = sampler.sample_causal_neighborhood(
        full_graph=None,
        tracker=tr,
        seed_nodes={
            NODE_USER: torch.tensor([unseen_u], dtype=torch.long),
            NODE_HOST: torch.empty(0, dtype=torch.long),
        },
        query_time=25.0,
    )
    assert unseen_u in sub_cold.subgraph_data[NODE_USER].node_id.tolist()
    assert sub_cold.subgraph_data[REL_R1].edge_index.size(1) == 0

    # Single-event SubgraphSizeLimitError raises cleanly before materialization
    tr2, qt2 = _build_tracker("dense", compact_after=True)
    with pytest.raises(SubgraphSizeLimitError):
        list(
            sample_subbatches_with_midpoint_split(
                items=[0],
                sampler=sampler,
                build_seeds_fn=lambda _: {
                    NODE_USER: torch.tensor([0]),
                    NODE_HOST: torch.tensor([0, 1]),
                },
                query_time=qt2,
                tracker=tr2,
                e_subbatch_target=90_000,
                emergency_max_edges=2,
            )
        )


def test_v14_checkpoint_save_resume_and_backend_compatibility(tmp_path: Path) -> None:
    """v1.4 checkpoint resume works within matching backend and rejects cross-backend loads."""
    tr, qt = _build_tracker("dense", compact_after=True)
    seeds = {NODE_USER: torch.tensor([0, 1]), NODE_HOST: torch.tensor([0, 1])}

    # 1. cpp_csr checkpoint save/resume produces identical next batch
    s_cpp = HeteroNeighborSampler(
        fanout=[6, 4], seed=42, rng_backend="cpp_csr", rng_algorithm="splitmix64", use_native=True
    )
    s_cpp._next_cpp_probe_seed()  # advance RNG state deterministically

    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "cpp_ckpt"),
        log_dir=str(tmp_path / "cpp_log"),
    )
    eng = GNNTrainingEngine(cfg, neighbor_sampler=s_cpp)
    ckpt = eng.create_checkpoint(epoch=1, best_metric_val=0.1, best_metric_name="val_mrr")
    assert ckpt.neighbor_sampler_rng_state["backend"] == "cpp_csr"
    ckpt_path = eng.checkpoints.save(ckpt, filename="cpp_v14.pt")

    cfg_res = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "cpp_res_ckpt"),
        log_dir=str(tmp_path / "cpp_res_log"),
        resume_checkpoint_path=str(ckpt_path),
    )
    s_cpp_res = HeteroNeighborSampler(
        fanout=[6, 4], seed=999, rng_backend="cpp_csr", rng_algorithm="splitmix64", use_native=True
    )
    GNNTrainingEngine(cfg_res, neighbor_sampler=s_cpp_res)

    out_a = s_cpp.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=qt
    )
    out_b = s_cpp_res.sample_causal_neighborhood(
        full_graph=None, tracker=tr, seed_nodes=seeds, query_time=qt
    )
    _assert_subgraphs_identical(out_a, out_b)

    # 2. Cross-backend loading MUST reject cleanly
    s_legacy = HeteroNeighborSampler(fanout=[6, 4], seed=42, rng_backend="torch_legacy")
    with pytest.raises(ValueError, match="Incompatible sampler backend"):
        GNNTrainingEngine(cfg_res, neighbor_sampler=s_legacy)


def test_fallback_when_native_unavailable() -> None:
    """Sampler seamlessly falls back to pure Python when native extension is unavailable."""
    tr, qt = _build_tracker("sparse", compact_after=True)
    with patch("graphsentinel.graph.sampler.is_native_csr_available", return_value=False):
        s_fb = HeteroNeighborSampler(fanout=[6, 4], seed=42, use_native=True)
        out = s_fb.sample_causal_neighborhood(
            full_graph=None,
            tracker=tr,
            seed_nodes={NODE_USER: torch.tensor([0, 1]), NODE_HOST: torch.tensor([0, 1])},
            query_time=qt,
        )
        assert out.batch_size == 2
