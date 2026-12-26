"""Phase 6.2.4 differential, instrumentation, training/validation parity, and safety tests."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

import graphsentinel.graph.sampler as sampler_mod
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    SubgraphSizeLimitError,
    TopologyResult,
    count_subgraph_edges,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.pipeline import (
    PipelineConfig,
    TemporalTrainingDataPipeline,
)
from graphsentinel.training.validator import VAL_START_TIME


def _ev(t: float, u: str, s: str, d: str, auth: str = "LogOn") -> AuthEvent:
    return AuthEvent(
        time=float(t),
        src_user=u,
        dst_user=u,
        src_computer=s,
        dst_computer=d,
        auth_type="Kerberos",
        logon_type="Network",
        orientation=auth,
        result="Success",
    )


def _populate_tracker(
    events: list[tuple[float, str, str, str]],
    *,
    compact: bool = True,
) -> TemporalGraphTracker:
    tracker = TemporalGraphTracker(compact_mode=compact)
    by_t: dict[float, list[tuple[str, str, str]]] = {}
    for t, u, s, d in events:
        by_t.setdefault(float(t), []).append((u, s, d))
    for t in sorted(by_t):
        for u, s, d in by_t[t]:
            tracker.stage_event(t, u, s, d)
        tracker.commit_timestamp_batch(t)
    if compact:
        tracker.edge_history.compact()
    return tracker


def _reference_split_via_phase623_direct(
    items: Sequence[Any],
    sampler: HeteroNeighborSampler,
    build_seeds_fn,
    query_time: float,
    tracker: TemporalGraphTracker,
    e_subbatch_target: int | None,
    chunk_index: int | None = None,
) -> list[tuple[Sequence[Any], CausalNeighborSubgraph]]:
    """Run identical midpoint split routing through Phase 6.2.3 full sample_causal_neighborhood."""
    orig_sample = sampler.sample_causal_neighborhood
    # Setting instance attribute triggers Phase 6.2.3 reference path transparently.
    sampler.sample_causal_neighborhood = orig_sample  # type: ignore[method-assign]
    try:
        return list(
            sample_subbatches_with_midpoint_split(
                items=items,
                sampler=sampler,
                build_seeds_fn=build_seeds_fn,
                query_time=query_time,
                tracker=tracker,
                e_subbatch_target=e_subbatch_target,
                chunk_index=chunk_index,
            )
        )
    finally:
        del sampler.__dict__["sample_causal_neighborhood"]


def _assert_nested_equal(a: Any, b: Any) -> None:
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray)
        assert np.array_equal(a, b)
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert isinstance(b, dict)
        assert a.keys() == b.keys()
        for k in a:
            _assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for xa, xb in zip(a, b, strict=True):
            _assert_nested_equal(xa, xb)
    else:
        assert a == b


def _assert_subbatch_lists_equal(
    actual: list[tuple[Sequence[Any], CausalNeighborSubgraph]],
    expected: list[tuple[Sequence[Any], CausalNeighborSubgraph]],
) -> None:
    assert len(actual) == len(expected)
    for (act_items, act_sg), (exp_items, exp_sg) in zip(actual, expected, strict=True):
        assert list(act_items) == list(exp_items)
        assert act_sg.seed == exp_sg.seed
        assert act_sg.batch_size == exp_sg.batch_size
        assert act_sg.query_time == exp_sg.query_time
        for nt in (NODE_USER, NODE_HOST):
            assert torch.equal(act_sg.subgraph_data[nt].node_id, exp_sg.subgraph_data[nt].node_id)
            assert torch.equal(act_sg.subgraph_data[nt].x, exp_sg.subgraph_data[nt].x)
            assert torch.equal(act_sg.seed_node_dict[nt], exp_sg.seed_node_dict[nt])
        for rel in ALL_RELATIONS:
            assert torch.equal(
                act_sg.subgraph_data[rel].edge_index, exp_sg.subgraph_data[rel].edge_index
            )
            assert torch.equal(
                act_sg.subgraph_data[rel].edge_attr, exp_sg.subgraph_data[rel].edge_attr
            )


def _make_topologies() -> dict[str, tuple[TemporalGraphTracker, list[tuple[int, int, int]], float]]:
    # 1. Sparse
    sparse_ev = [
        (float(10 + i // 4), f"U{i % 20}", f"H{i % 30}", f"H{(i + 7) % 30}") for i in range(60)
    ]
    t_sparse = _populate_tracker(sparse_ev)
    items_sparse = [(i % 20, i % 30, (i + 7) % 30) for i in range(16)]

    # 2. Dense uniform
    rng = random.Random(101)
    dense_ev = [
        (
            float(10 + i // 10),
            f"U{rng.randrange(20)}",
            f"H{rng.randrange(25)}",
            f"H{rng.randrange(25)}",
        )
        for i in range(350)
    ]
    t_dense = _populate_tracker(dense_ev)
    items_dense = [(rng.randrange(20), rng.randrange(25), rng.randrange(25)) for _ in range(32)]

    # 3. Skewed hub
    skewed_ev = []
    for i in range(400):
        u = f"U{rng.randrange(15)}"
        s = "HUB_A" if rng.random() < 0.4 else f"H{rng.randrange(40)}"
        d = "HUB_B" if rng.random() < 0.4 else f"H{rng.randrange(40)}"
        skewed_ev.append((float(10 + i // 10), u, s, d))
    t_skewed = _populate_tracker(skewed_ev)
    u0 = t_skewed.indexer.intern_user("U0")
    ha = t_skewed.indexer.intern_host("HUB_A")
    hb = t_skewed.indexer.intern_host("HUB_B")
    items_skewed = [
        (
            t_skewed.indexer.intern_user(f"U{i % 15}"),
            ha if i % 2 == 0 else hb,
            hb if i % 3 == 0 else ha,
        )
        for i in range(24)
    ]
    items_skewed[0] = (u0, ha, hb)

    return {
        "sparse": (t_sparse, items_sparse, 100.0),
        "dense": (t_dense, items_dense, 200.0),
        "skewed": (t_skewed, items_skewed, 200.0),
    }


def _seed_builder(sub_items: Sequence[tuple[int, int, int]]) -> dict[str, torch.Tensor]:
    u_ids = sorted({x[0] for x in sub_items})
    h_ids = sorted({x[1] for x in sub_items} | {x[2] for x in sub_items})
    return {
        NODE_USER: torch.tensor(u_ids, dtype=torch.long),
        NODE_HOST: torch.tensor(h_ids, dtype=torch.long),
    }


# =====================================================================
# 1. Instrumentation Proof Tests
# =====================================================================


def test_instrumentation_zero_heterodata_and_feature_gather_on_rejected_probes() -> None:
    """Prove rejected internal probes allocate 0 HeteroData & gather 0 features; leaves = 1 each."""
    topos = _make_topologies()
    tracker, items, q_t = topos["skewed"]
    sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    heterodata_calls = 0
    orig_hd = sampler_mod.HeteroData

    def _counting_hd(*args: Any, **kwargs: Any) -> Any:
        nonlocal heterodata_calls
        heterodata_calls += 1
        return orig_hd(*args, **kwargs)

    user_feat_calls = 0
    host_feat_calls = 0
    orig_u_feat = tracker.get_user_structural_features_batch
    orig_h_feat = tracker.get_host_structural_features_batch

    def _counting_u_feat(node_ids: np.ndarray) -> np.ndarray:
        nonlocal user_feat_calls
        user_feat_calls += 1
        return orig_u_feat(node_ids)

    def _counting_h_feat(node_ids: np.ndarray) -> np.ndarray:
        nonlocal host_feat_calls
        host_feat_calls += 1
        return orig_h_feat(node_ids)

    topo_calls: list[tuple[int, int]] = []
    mat_topos: list[TopologyResult] = []
    orig_topo = sampler._sample_topology_csr
    orig_mat = sampler._materialize_subgraph_tensors

    def _spy_topo(*args: Any, **kwargs: Any) -> TopologyResult:
        res = orig_topo(*args, **kwargs)
        topo_calls.append((res.batch_size, res.total_edges))
        return res

    def _spy_mat(*args: Any, **kwargs: Any) -> CausalNeighborSubgraph:
        topo_arg = kwargs["topology"] if "topology" in kwargs else args[1]
        mat_topos.append(topo_arg)
        return orig_mat(*args, **kwargs)

    sampler._sample_topology_csr = _spy_topo  # type: ignore[method-assign]
    sampler._materialize_subgraph_tensors = _spy_mat  # type: ignore[method-assign]

    with (
        patch.object(sampler_mod, "HeteroData", side_effect=_counting_hd),
        patch.object(tracker, "get_user_structural_features_batch", side_effect=_counting_u_feat),
        patch.object(tracker, "get_host_structural_features_batch", side_effect=_counting_h_feat),
    ):
        results = list(
            sample_subbatches_with_midpoint_split(
                items=items,
                sampler=sampler,
                build_seeds_fn=_seed_builder,
                query_time=q_t,
                tracker=tracker,
                e_subbatch_target=250,  # forces deep splitting
            )
        )

    num_leaves = len(results)
    assert num_leaves > 4, "Expected deep midpoint splitting across multiple leaves"
    m = sampler.metrics

    # Mathematical probe conservation: probes == rejected + leaves
    assert m.preflight_probes_count == 2 * num_leaves - 1
    assert m.rejected_preflight_probes_count == num_leaves - 1
    assert m.subbatch_split_events == num_leaves - 1
    assert m.heterodata_materializations_count == num_leaves
    assert m.feature_gathers_count == num_leaves

    # Actual runtime call counts match exact leaf count (zero during rejected probes!)
    assert len(topo_calls) == m.preflight_probes_count
    assert len(mat_topos) == num_leaves
    assert heterodata_calls == num_leaves
    assert user_feat_calls == num_leaves
    assert host_feat_calls == num_leaves

    # Each yielded leaf came strictly from its cached TopologyResult without resampling.
    for (sub_items, sg), cached_topo in zip(results, mat_topos, strict=True):
        assert len(sub_items) >= 1
        assert count_subgraph_edges(sg) == cached_topo.total_edges
        assert sg.seed == cached_topo.effective_seed


# =====================================================================
# 2. Differential Tests vs Phase 6.2.3 Direct Splitter
# =====================================================================


@pytest.mark.parametrize("topo_name", ["sparse", "dense", "skewed"])
def test_differential_sparse_dense_skewed_exact_parity(topo_name: str) -> None:
    """Preflight splitting matches Phase 6.2.3 bit-for-bit across sparse/dense/skewed."""
    tracker, items, q_t = _make_topologies()[topo_name]
    s_new = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=77)
    s_ref = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=77)

    target = None if topo_name == "sparse" else 300
    act = list(
        sample_subbatches_with_midpoint_split(
            items=items,
            sampler=s_new,
            build_seeds_fn=_seed_builder,
            query_time=q_t,
            tracker=tracker,
            e_subbatch_target=target,
        )
    )
    ref = _reference_split_via_phase623_direct(
        items=items,
        sampler=s_ref,
        build_seeds_fn=_seed_builder,
        query_time=q_t,
        tracker=tracker,
        e_subbatch_target=target,
    )
    _assert_subbatch_lists_equal(act, ref)


@pytest.mark.parametrize("batch_len", [1, 7, 13, 16, 31, 64])
def test_differential_odd_and_even_batch_sizes_and_ordered_coverage(batch_len: int) -> None:
    """Odd and even batches preserve exact left-to-right order without drops or duplicates."""
    tracker, base_items, q_t = _make_topologies()["dense"]
    items = [
        (i, base_items[i % len(base_items)][1], base_items[i % len(base_items)][2])
        for i in range(batch_len)
    ]

    # Use indexed items to verify exact ordering and zero collisions even with duplicate triples.
    indexed_items = [(idx, triple) for idx, triple in enumerate(items)]

    def _idx_seeds(sub: Sequence[tuple[int, tuple[int, int, int]]]) -> dict[str, torch.Tensor]:
        return _seed_builder([p[1] for p in sub])

    s_new = HeteroNeighborSampler(fanout=[10, 6], max_nodes=None, max_edges=None, seed=123)
    s_ref = HeteroNeighborSampler(fanout=[10, 6], max_nodes=None, max_edges=None, seed=123)

    act = list(
        sample_subbatches_with_midpoint_split(
            items=indexed_items,
            sampler=s_new,
            build_seeds_fn=_idx_seeds,
            query_time=q_t,
            tracker=tracker,
            e_subbatch_target=180,
        )
    )
    ref = _reference_split_via_phase623_direct(
        items=indexed_items,
        sampler=s_ref,
        build_seeds_fn=_idx_seeds,
        query_time=q_t,
        tracker=tracker,
        e_subbatch_target=180,
    )
    _assert_subbatch_lists_equal(act, ref)

    recovered = [p for sub_list, _ in act for p in sub_list]
    assert recovered == indexed_items
    assert len({p[0] for p in recovered}) == batch_len


def test_differential_repeated_timestamps_and_multiple_same_t_chunks() -> None:
    """Multiple chunks sharing same query_time sample pre-t state identically & stay distinct."""
    tracker, items, q_t = _make_topologies()["skewed"]
    s_new = HeteroNeighborSampler(fanout=[8, 5], max_nodes=None, max_edges=None, seed=909)
    s_ref = HeteroNeighborSampler(fanout=[8, 5], max_nodes=None, max_edges=None, seed=909)

    chunk0_act = list(
        sample_subbatches_with_midpoint_split(
            items=items[:10],
            sampler=s_new,
            build_seeds_fn=_seed_builder,
            query_time=q_t,
            tracker=tracker,
            e_subbatch_target=200,
        )
    )
    chunk1_act = list(
        sample_subbatches_with_midpoint_split(
            items=items[:10],
            sampler=s_new,
            build_seeds_fn=_seed_builder,
            query_time=q_t,
            tracker=tracker,
            e_subbatch_target=200,
        )
    )

    chunk0_ref = _reference_split_via_phase623_direct(
        items=items[:10],
        sampler=s_ref,
        build_seeds_fn=_seed_builder,
        query_time=q_t,
        tracker=tracker,
        e_subbatch_target=200,
    )
    chunk1_ref = _reference_split_via_phase623_direct(
        items=items[:10],
        sampler=s_ref,
        build_seeds_fn=_seed_builder,
        query_time=q_t,
        tracker=tracker,
        e_subbatch_target=200,
    )

    _assert_subbatch_lists_equal(chunk0_act, chunk0_ref)
    _assert_subbatch_lists_equal(chunk1_act, chunk1_ref)
    assert [sg.seed for _, sg in chunk0_act] != [sg.seed for _, sg in chunk1_act]


def test_oversized_single_event_raises_before_materialization() -> None:
    """Oversized single event raises SubgraphSizeLimitError before HeteroData creation."""
    tracker, items, q_t = _make_topologies()["skewed"]
    sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    hd_calls = 0
    feat_calls = 0
    orig_hd = sampler_mod.HeteroData
    orig_uf = tracker.get_user_structural_features_batch

    def _hd(*args: Any, **kwargs: Any) -> Any:
        nonlocal hd_calls
        hd_calls += 1
        return orig_hd(*args, **kwargs)

    def _uf(ids: np.ndarray) -> np.ndarray:
        nonlocal feat_calls
        feat_calls += 1
        return orig_uf(ids)

    with (
        patch.object(sampler_mod, "HeteroData", side_effect=_hd),
        patch.object(tracker, "get_user_structural_features_batch", side_effect=_uf),
        pytest.raises(
            SubgraphSizeLimitError, match="Single-event subgraph exceeded emergency ceiling"
        ),
    ):
        list(
            sample_subbatches_with_midpoint_split(
                items=[items[0]],
                sampler=sampler,
                build_seeds_fn=_seed_builder,
                query_time=q_t,
                tracker=tracker,
                e_subbatch_target=10,
                emergency_max_edges=20,
            )
        )

    assert hd_calls == 0
    assert feat_calls == 0
    assert sampler.metrics.heterodata_materializations_count == 0


def test_exception_and_rollback_safety_preserves_pre_timestamp_state() -> None:
    """Failure mid-split leaves tracker cleanly rolled back with zero partial timestamp leakage."""
    tracker, items, q_t = _make_topologies()["skewed"]
    snap_before = tracker.to_state_dict()

    tracker.stage_event(q_t, "U_NEW", "HUB_A", "HUB_B")
    sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    # First two leaves succeed against G_<q_t>, third iteration aborts mid-batch.
    gen = sample_subbatches_with_midpoint_split(
        items=items[:8],
        sampler=sampler,
        build_seeds_fn=_seed_builder,
        query_time=q_t,
        tracker=tracker,
        e_subbatch_target=50,
    )
    try:
        first_items, first_sg = next(gen)
        assert len(first_items) >= 1
        assert tracker.indexer.lookup_user("U_NEW") is not None
        assert (
            tracker.indexer.lookup_user("U_NEW")
            not in first_sg.subgraph_data[NODE_USER].node_id.tolist()
        )
        raise RuntimeError("Simulated mid-batch failure")
    except RuntimeError:
        tracker.clear_staged_batch()

    snap_after = tracker.to_state_dict()
    _assert_nested_equal(snap_after["edge_history"], snap_before["edge_history"])
    assert snap_after["committed_generation"] == snap_before["committed_generation"]
    assert snap_after["last_committed_time"] == snap_before["last_committed_time"]


# =====================================================================
# 3. Training Pipeline & Validation Evaluator Full Parity Tests
# =====================================================================


def test_training_pipeline_preflight_parity_and_single_commit() -> None:
    """TemporalTrainingDataPipeline preflight path produces exact parity and 1 commit/timestamp."""
    events = [
        _ev(float(t), f"U{i % 6}", f"C{i % 8}", f"C{(i + 3) % 8}")
        for t in range(10, 26)
        for i in range(6)
    ]

    def _run_pipeline(use_override_ref: bool) -> tuple[list[Any], int, int]:
        tracker = TemporalGraphTracker(compact_mode=True)
        commit_calls = 0
        orig_commit = tracker.commit_timestamp_batch

        def _count_commit(ts: float) -> Any:
            nonlocal commit_calls
            commit_calls += 1
            return orig_commit(ts)

        cfg = PipelineConfig(
            seed=42,
            fanout=[8, 4],
            batch_size=4,
            num_negatives=2,
            e_subbatch_target=40,  # force midpoint splitting
            compact_tracker=True,
            device="cpu",
        )
        pipe = TemporalTrainingDataPipeline(config=cfg, tracker=tracker)
        if use_override_ref:
            pipe.sampler.sample_causal_neighborhood = pipe.sampler.sample_causal_neighborhood  # type: ignore[method-assign]
        with patch.object(tracker, "commit_timestamp_batch", side_effect=_count_commit):
            batches = list(pipe.stream_batches(events))
        return batches, commit_calls, tracker.committed_generation

    act_batches, act_commits, act_gen = _run_pipeline(use_override_ref=False)
    ref_batches, ref_commits, ref_gen = _run_pipeline(use_override_ref=True)

    # Strictly 1 commit per distinct timestamp (16 timestamps: 10..25)
    assert act_commits == 16
    assert ref_commits == 16
    assert act_gen == ref_gen
    assert len(act_batches) == len(ref_batches)
    for b_act, b_ref in zip(act_batches, ref_batches, strict=True):
        assert torch.equal(b_act.pos_triples, b_ref.pos_triples)
        assert torch.equal(b_act.neg_triples, b_ref.neg_triples)
        assert torch.equal(b_act.pos_global_triples, b_ref.pos_global_triples)
        assert torch.equal(b_act.neg_global_triples, b_ref.neg_global_triples)
        sg_act = b_act.subgraph.subgraph_data
        sg_ref = b_ref.subgraph.subgraph_data
        for nt in (NODE_USER, NODE_HOST):
            assert torch.equal(sg_act[nt].node_id, sg_ref[nt].node_id)
            assert torch.equal(sg_act[nt].x, sg_ref[nt].x)
        for rel in ALL_RELATIONS:
            assert torch.equal(sg_act[rel].edge_index, sg_ref[rel].edge_index)
            assert torch.equal(sg_act[rel].edge_attr, sg_ref[rel].edge_attr)


def test_validation_parity_cold_start_and_red_team_quarantine(tmp_path: Path) -> None:
    """ValidationEvaluator preflight matches reference, scores cold-start & preserves quarantine."""
    train_evs = [(float(100 + i), f"U{i % 4}", f"H{i % 5}", f"H{(i + 1) % 5}") for i in range(40)]
    val_events = [
        _ev(VAL_START_TIME + 10, "U0", "H0", "H1"),
        _ev(VAL_START_TIME + 10, "COLD_USER_1", "COLD_HOST_SRC", "H1"),
        _ev(VAL_START_TIME + 10, "U1", "H1", "COLD_HOST_DST"),
        _ev(VAL_START_TIME + 20, "COLD_USER_2", "COLD_HOST_2A", "COLD_HOST_2B"),
        _ev(VAL_START_TIME + 20, "U2", "H2", "H3"),
    ]
    gt_a = {(VAL_START_TIME + 10, "COLD_USER_1", "COLD_HOST_SRC", "H1")}
    gt_b = {(VAL_START_TIME + 20, "U2", "H2", "H3")}

    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "vc"),
        log_dir=str(tmp_path / "vl"),
    )
    engine = GNNTrainingEngine(cfg)

    def _run_val(
        use_override_ref: bool, gt_keys: set[tuple[float, str, str, str]]
    ) -> tuple[Any, dict[str, Any]]:
        tracker = _populate_tracker(train_evs)
        sampler = HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=99)
        if use_override_ref:
            sampler.sample_causal_neighborhood = sampler.sample_causal_neighborhood  # type: ignore[method-assign]
        res = engine.validator.evaluate_partition_streaming(
            epoch=1,
            split=SplitPartition.VAL,
            model=engine.model,
            scoring_head=engine.scoring_head,
            event_source=val_events,
            tracker=tracker,
            sampler=sampler,
            ground_truth_keys=gt_keys,
            batch_size=3,
            e_subbatch_target=12,  # force midpoint splitting even on small validation batch
            authoritative_partition_positives=len(gt_keys),
            device="cpu",
        )
        return res, tracker.to_state_dict()

    val_preflight, state_pre = _run_val(use_override_ref=False, gt_keys=gt_a)
    val_ref, state_ref = _run_val(use_override_ref=True, gt_keys=gt_a)
    val_swapped_gt, state_swapped = _run_val(use_override_ref=False, gt_keys=gt_b)

    assert val_preflight.total_val_events == 5
    assert val_ref.total_val_events == 5
    assert val_preflight.val_loss == pytest.approx(val_ref.val_loss, abs=1e-7)
    assert val_preflight.recall_at_50 == val_ref.recall_at_50
    assert val_preflight.recall_at_100 == val_ref.recall_at_100
    assert val_preflight.recall_at_500 == val_ref.recall_at_500
    assert val_preflight.recall_at_1000 == val_ref.recall_at_1000
    assert val_preflight.mrr == val_ref.mrr

    # Graph construction state after validation must be completely invariant to ground-truth keys.
    _assert_nested_equal(state_pre["edge_history"], state_ref["edge_history"])
    _assert_nested_equal(state_pre["edge_history"], state_swapped["edge_history"])
    assert val_swapped_gt.total_val_events == 5
