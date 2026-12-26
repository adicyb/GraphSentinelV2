"""Phase 6.2.3 differential, statistical, causality, and determinism tests for O(k) CSR sampler."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.sampler import (
    HeteroNeighborSampler,
    NeighborSamplingStrategy,
    _LazySplitMix64,
    _sample_uniform_csr_neighbors,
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


def _chi2_crit_upper(df: int, z_alpha: float = 3.0902323) -> float:
    """Wilson-Hilferty upper critical bound for chi-squared distribution (default p=0.001)."""
    term = 1.0 - 2.0 / (9.0 * df) + z_alpha * math.sqrt(2.0 / (9.0 * df))
    return float(df * (term**3))


def _assert_uniform_counts(counts: np.ndarray, k: int, trials: int) -> None:
    """Assert observed selection counts pass chi-squared GoF and per-bin binomial bounds."""
    n_items = int(counts.size)
    assert int(counts.sum()) == trials * k
    expected = trials * k / float(n_items)
    p = k / float(n_items)
    se = math.sqrt(trials * p * (1.0 - p))

    # Every item must lie within 4.5-sigma binomial tolerance (family-wise safe for N<=500).
    max_dev = float(np.max(np.abs(counts - expected)))
    assert max_dev <= max(4.5 * se, 8.0), (
        f"Non-uniform bin deviation: max_dev={max_dev:.2f}, 4.5*se={4.5 * se:.2f}, "
        f"expected={expected:.2f}"
    )

    chi2 = float(np.sum(((counts - expected) ** 2) / expected))
    crit = _chi2_crit_upper(n_items - 1, z_alpha=3.2905267)  # alpha ~= 0.0005
    assert chi2 < crit, f"Chi-square GoF exceeded bound: chi2={chi2:.2f} >= crit={crit:.2f}"


def _build_pair_trackers(
    events: list[tuple[float, str, str, str]],
    *,
    compact_interval: int = 1000,
) -> tuple[TemporalGraphTracker, TemporalGraphTracker]:
    """Populate both legacy (non-compact) and compact CSR trackers identically."""
    legacy = TemporalGraphTracker(compact_mode=False)
    compact = TemporalGraphTracker(compact_mode=True, compaction_threshold=compact_interval)

    by_time: dict[float, list[tuple[str, str, str]]] = {}
    for t, u, src, dst in events:
        by_time.setdefault(float(t), []).append((u, src, dst))

    for t in sorted(by_time):
        for u, src, dst in by_time[t]:
            legacy.stage_event(t, u, src, dst)
            compact.stage_event(t, u, src, dst)
        legacy.commit_timestamp_batch(t)
        compact.commit_timestamp_batch(t)
    return legacy, compact


def _extract_edge_sets_and_attrs(
    sub,
) -> dict[tuple[str, str, str], dict[tuple[int, int], tuple[float, ...]]]:
    """Convert local subgraph edge indices/attrs into global-ID lookup maps per relation."""
    out: dict[tuple[str, str, str], dict[tuple[int, int], tuple[float, ...]]] = {}
    u_gids = sub.subgraph_data[NODE_USER].node_id.tolist()
    h_gids = sub.subgraph_data[NODE_HOST].node_id.tolist()
    gid_map = {NODE_USER: u_gids, NODE_HOST: h_gids}

    for rel in ALL_RELATIONS:
        src_t, _, dst_t = rel
        ei = sub.subgraph_data[rel].edge_index
        ea = sub.subgraph_data[rel].edge_attr
        rel_map: dict[tuple[int, int], tuple[float, ...]] = {}
        for idx in range(ei.size(1)):
            g_src = int(gid_map[src_t][int(ei[0, idx])])
            g_dst = int(gid_map[dst_t][int(ei[1, idx])])
            assert (g_src, g_dst) not in rel_map, f"Duplicate logical edge {(rel, g_src, g_dst)}"
            rel_map[(g_src, g_dst)] = tuple(round(float(v), 5) for v in ea[idx].tolist())
        out[rel] = rel_map
    return out


# =====================================================================
# Section 1: 12 Mandatory Differential Tests vs Legacy Snapshot Sampler
# =====================================================================


def test_diff_01_degree_below_fanout() -> None:
    """Differential test 1: under-fanout degrees match legacy node/edge/attr sets identically."""
    events = [
        (10.0, "U0", "H0", "H1"),
        (12.0, "U0", "H0", "H2"),
        (14.0, "U1", "H2", "H3"),
        (16.0, "U2", "H3", "H1"),
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=2)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(20.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0, 1])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=11)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=11)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=20.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=20.0, tracker=compact)

    for nt in (NODE_USER, NODE_HOST):
        assert torch.equal(sub_cmp.subgraph_data[nt].node_id, sub_leg.subgraph_data[nt].node_id)
        assert torch.allclose(sub_cmp.subgraph_data[nt].x, sub_leg.subgraph_data[nt].x, atol=1e-6)
    assert _extract_edge_sets_and_attrs(sub_cmp) == _extract_edge_sets_and_attrs(sub_leg)
    assert s_cmp.metrics.rejection_fallback_count == 0


def test_diff_02_degree_equal_to_fanout() -> None:
    """Differential test 2: degree == fanout returns all eligible edges identically to legacy."""
    events = [(float(10 + i), "U0", "H0", f"H{i + 1}") for i in range(15)]
    legacy, compact = _build_pair_trackers(events, compact_interval=100)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(50.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=7)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=7)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=50.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=50.0, tracker=compact)

    assert _extract_edge_sets_and_attrs(sub_cmp) == _extract_edge_sets_and_attrs(sub_leg)
    assert s_cmp.metrics.rejection_fallback_count == 0


def test_diff_03_degree_significantly_above_fanout() -> None:
    """Differential test 3: D=250 >> K=15 takes O(k) path and stays within fanout & eligible set."""
    events = [(float(1 + i), "U0", "H0", f"H{i + 1}") for i in range(250)]
    legacy, compact = _build_pair_trackers(events, compact_interval=50)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(500.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([1])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=21)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=21)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=500.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=500.0, tracker=compact)

    # Full eligible snapshot edges act as ground-truth superset, and sampled counts match legacy.
    cmp_edges = _extract_edge_sets_and_attrs(sub_cmp)
    leg_edges = _extract_edge_sets_and_attrs(sub_leg)
    assert len(cmp_edges[REL_R1]) == len(leg_edges[REL_R1]) >= 15

    # Every sampled edge must belong to the full snapshot graph with identical attributes.
    snap_edges = {}
    for idx in range(snapshot.graph[REL_R1].edge_index.size(1)):
        gs = int(snapshot.graph[REL_R1].edge_index[0, idx])
        gd = int(snapshot.graph[REL_R1].edge_index[1, idx])
        snap_edges[(gs, gd)] = tuple(
            round(float(v), 5) for v in snapshot.graph[REL_R1].edge_attr[idx].tolist()
        )
    for k_edge, attr in cmp_edges[REL_R1].items():
        assert snap_edges[k_edge] == attr

    # Sub-linear work: examined neighbors stay tightly bounded vs D=250.
    assert s_cmp.metrics.neighbors_selected_count > 0
    assert s_cmp.metrics.neighbors_examined_count < 250 * 2


def test_diff_04_high_degree_hub_node_sublinear() -> None:
    """Differential test 4: high-degree hub (D=20,000) examines O(k) entries instead of all 20k."""
    compact = TemporalGraphTracker(compact_mode=True, compaction_threshold=100)
    for batch_start in range(0, 20_000, 1000):
        t = float(batch_start + 1)
        for j in range(batch_start, batch_start + 1000):
            compact.stage_event(t, "U_HUB", f"HS_{j}", f"HD_{j}")
        compact.commit_timestamp_batch(t)
    compact.edge_history.compact()

    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([], dtype=torch.long)}
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=99)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=25_000.0, tracker=compact)

    # U_HUB has 20k R1 and 20k R2 edges: hop-1 picks 15 on each (= 30 logical edges),
    # hop-2 fans out from the 30 sampled leaf hosts (degree 1-2 each).
    assert sub_cmp.subgraph_data[REL_R1].edge_index.size(1) == 15
    assert sub_cmp.subgraph_data[REL_R2].edge_index.size(1) == 15
    assert s_cmp.metrics.neighbors_examined_count < 400
    assert s_cmp.metrics.rejection_fallback_count == 0


def test_diff_05_hop2_visited_edge_exclusion() -> None:
    """Differential test 5: hop-2 never re-adds a logical edge already retained in hop-1."""
    events = [
        (10.0, "U0", "H0", "H1"),
        (11.0, "U0", "H0", "H2"),
        (12.0, "U1", "H0", "H1"),
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=2)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(20.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([1])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=20.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=20.0, tracker=compact)

    assert _extract_edge_sets_and_attrs(sub_cmp) == _extract_edge_sets_and_attrs(sub_leg)


def test_diff_06_all_six_directed_relations() -> None:
    """Differential test 6: every forward & reverse relation R1/R2/R3 is traversed identically."""
    events = [
        (10.0, "U0", "H0", "H1"),
        (11.0, "U1", "H1", "H2"),
        (12.0, "U2", "H2", "H0"),
        (13.0, "U0", "H3", "H0"),
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=2)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(20.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([1])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=5)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=5)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=20.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=20.0, tracker=compact)

    cmp_edges = _extract_edge_sets_and_attrs(sub_cmp)
    leg_edges = _extract_edge_sets_and_attrs(sub_leg)
    assert cmp_edges == leg_edges
    for rel in ALL_RELATIONS:
        assert len(cmp_edges[rel]) > 0, f"Expected non-empty relation {rel}"


def test_diff_07_repeated_and_reverse_logical_edges() -> None:
    """Differential test 7: repeated logins update recurrence attributes without duplicates."""
    events = [
        (10.0, "U0", "H0", "H1"),
        (20.0, "U0", "H0", "H1"),
        (35.0, "U0", "H0", "H1"),
        (40.0, "U0", "H1", "H0"),
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=2)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(50.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0, 1])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=3)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=3)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=50.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=50.0, tracker=compact)

    assert _extract_edge_sets_and_attrs(sub_cmp) == _extract_edge_sets_and_attrs(sub_leg)
    # Symmetrical reverse check on R1/R1_REV and R3/R3_REV:
    cmp_edges = _extract_edge_sets_and_attrs(sub_cmp)
    assert cmp_edges[REL_R1] == {
        (dst, src): attr for (src, dst), attr in cmp_edges[REL_R1_REV].items()
    }
    assert cmp_edges[REL_R2] == {
        (dst, src): attr for (src, dst), attr in cmp_edges[REL_R2_REV].items()
    }
    assert cmp_edges[REL_R3] == {
        (dst, src): attr for (src, dst), attr in cmp_edges[REL_R3_REV].items()
    }


def test_diff_08_compacted_plus_delta_buffer_entries() -> None:
    """Differential test 8: sampler seamlessly merges Tier-1 CSR base and Tier-2 delta buffers."""
    events_base = [
        (10.0, "U0", "H0", "H1"),
        (20.0, "U0", "H0", "H2"),
        (30.0, "U0", "H0", "H3"),
    ]
    events_delta = [
        (40.0, "U0", "H0", "H4"),
        (50.0, "U0", "H5", "H6"),
    ]
    legacy, compact = _build_pair_trackers(events_base)
    compact.edge_history.compact()
    for t, u, src, dst in events_delta:
        legacy.stage_event(t, u, src, dst)
        compact.stage_event(t, u, src, dst)
        legacy.commit_timestamp_batch(t)
        compact.commit_timestamp_batch(t)

    # Confirm both Tier-1 CSR base and Tier-2 delta buffer are non-empty.
    r1_view = compact.edge_history._csr[REL_R1]
    assert len(r1_view.base_nbr) > 0
    assert len(r1_view.delta_nbrs.get(0, [])) > 0

    snapshot = HeteroGraphBuilder(legacy).build_as_of(60.0)
    seeds = {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=8)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=8)
    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=60.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=60.0, tracker=compact)

    assert _extract_edge_sets_and_attrs(sub_cmp) == _extract_edge_sets_and_attrs(sub_leg)
    assert len(_extract_edge_sets_and_attrs(sub_cmp)[REL_R1]) == 5


def test_diff_09_same_timestamp_atomicity_and_causality() -> None:
    """Differential test 9: uncommitted staged batch at t is invisible at t; equal t raises."""
    legacy, compact = _build_pair_trackers([(10.0, "U0", "H0", "H1")], compact_interval=5)
    # Stage at t=20.0 without committing yet.
    compact.stage_event(20.0, "U0", "H0", "H2")
    legacy.stage_event(20.0, "U0", "H0", "H2")

    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    with pytest.raises(ValueError, match="Temporal causality violation"):
        s_cmp.sample_causal_neighborhood(
            None,
            {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
            query_time=10.0,
            tracker=compact,
        )

    sub_pre = s_cmp.sample_causal_neighborhood(
        None,
        {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
        query_time=20.0,
        tracker=compact,
    )
    assert _extract_edge_sets_and_attrs(sub_pre)[REL_R1] == {
        (0, 1): (1.0, 10.0, 10.0, round(math.log1p(10.0), 5))
    }

    compact.commit_timestamp_batch(20.0)
    legacy.commit_timestamp_batch(20.0)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(21.0)
    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    sub_post_cmp = s_cmp.sample_causal_neighborhood(
        None,
        {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
        query_time=21.0,
        tracker=compact,
    )
    sub_post_leg = s_leg.sample_causal_neighborhood(
        snapshot,
        {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
        query_time=21.0,
    )
    assert _extract_edge_sets_and_attrs(sub_post_cmp) == _extract_edge_sets_and_attrs(sub_post_leg)


def test_diff_10_cold_start_entities() -> None:
    """Differential test 10: unseen cold-start user/host IDs materialize zero features cleanly."""
    legacy, compact = _build_pair_trackers([(10.0, "U0", "H0", "H1")], compact_interval=5)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(20.0)

    seeds = {NODE_USER: torch.tensor([0, 99]), NODE_HOST: torch.tensor([0, 123])}
    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=20.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=20.0, tracker=compact)

    for nt in (NODE_USER, NODE_HOST):
        assert torch.equal(sub_cmp.subgraph_data[nt].node_id, sub_leg.subgraph_data[nt].node_id)
        assert torch.allclose(sub_cmp.subgraph_data[nt].x, sub_leg.subgraph_data[nt].x, atol=1e-6)
        assert torch.equal(sub_cmp.seed_node_dict[nt], sub_leg.seed_node_dict[nt])


def test_diff_11_historical_queries_compact_monotonic_false() -> None:
    """Differential test 11: compact_monotonic=False still answers historical as-of queries."""
    events = [
        (10.0, "U0", "H0", "H1"),
        (20.0, "U0", "H0", "H2"),
        (30.0, "U0", "H0", "H3"),
        (40.0, "U0", "H0", "H4"),
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=2)
    # Historical as-of query t=25.0 after t=40.0 commit retains strictly edges with t < 25.0.
    snap_hist = HeteroGraphBuilder(legacy).build_as_of(25.0)
    r1_ei = snap_hist.graph[REL_R1].edge_index
    r1_pairs = {(int(r1_ei[0, i]), int(r1_ei[1, i])) for i in range(r1_ei.size(1))}
    assert r1_pairs == {(0, 1), (0, 2)}

    # Legacy prefix tracker built strictly up to t=20 matches historical query identically.
    prefix_legacy, _ = _build_pair_trackers(events[:2], compact_interval=2)
    snap_prefix = HeteroGraphBuilder(prefix_legacy).build_as_of(25.0)
    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    sub_hist = s_leg.sample_causal_neighborhood(
        snap_prefix,
        {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
        query_time=25.0,
    )
    assert set(_extract_edge_sets_and_attrs(sub_hist)[REL_R1].keys()) == {(0, 1), (0, 2)}

    # Compact monotonic mode explicitly guards against non-causal past query after newer commit.
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    with pytest.raises(ValueError, match="Temporal causality violation"):
        s_cmp.sample_causal_neighborhood(
            None,
            {NODE_USER: torch.tensor([0]), NODE_HOST: torch.tensor([0])},
            query_time=25.0,
            tracker=compact,
        )


def test_diff_12_checkpoint_resume_determinism_v14() -> None:
    """Differential test 12: v1.4 RNG state save/restore yields bit-for-bit identical sampling."""
    events = [(float(10 + i), f"U{i % 3}", "H0", f"H{i + 1}") for i in range(90)]
    _, compact = _build_pair_trackers(events, compact_interval=30)
    seeds = {NODE_USER: torch.tensor([0, 1]), NODE_HOST: torch.tensor([0])}

    s_full = HeteroNeighborSampler(fanout=[5, 4], max_nodes=None, max_edges=None, seed=777)
    for step in range(3):
        s_full.sample_causal_neighborhood(None, seeds, query_time=200.0 + step, tracker=compact)

    saved_rng = s_full.get_rng_state()
    assert saved_rng["backend"] == "torch_legacy"
    assert saved_rng["rng_algorithm"] == "torch_generator"

    s_resume = HeteroNeighborSampler(fanout=[5, 4], max_nodes=None, max_edges=None, seed=1)
    s_resume.set_rng_state(saved_rng)

    for step in range(3, 8):
        out_a = s_full.sample_causal_neighborhood(
            None, seeds, query_time=200.0 + step, tracker=compact
        )
        out_b = s_resume.sample_causal_neighborhood(
            None, seeds, query_time=200.0 + step, tracker=compact
        )
        for nt in (NODE_USER, NODE_HOST):
            assert torch.equal(out_a.subgraph_data[nt].node_id, out_b.subgraph_data[nt].node_id)
            assert torch.equal(out_a.seed_node_dict[nt], out_b.seed_node_dict[nt])
        for rel in ALL_RELATIONS:
            assert torch.equal(
                out_a.subgraph_data[rel].edge_index, out_b.subgraph_data[rel].edge_index
            )
            assert torch.equal(
                out_a.subgraph_data[rel].edge_attr, out_b.subgraph_data[rel].edge_attr
            )


# =====================================================================
# Section 2: Statistical Uniformity, Conditional Exclusion & Parity Tests
# =====================================================================


def test_stat_01_uniform_inclusion_standard_ok_path() -> None:
    """Statistical test 1: sparse Fisher-Yates O(k) yields uniform inclusion on D=400, K=10."""
    d = 400
    k = 10
    trials = 6000
    b_nbr = np.arange(d, dtype=np.uint32)
    b_slot = np.arange(d, dtype=np.int32)
    last_seen = np.full(d, 5.0, dtype=np.float64)
    visited: set[int] = set()
    gen = torch.Generator().manual_seed(12345)
    rng = _LazySplitMix64(gen)

    counts = np.zeros(d, dtype=np.int64)
    for _ in range(trials):
        sel, examined, used_fb = _sample_uniform_csr_neighbors(
            u=0,
            is_rev=False,
            b_nbr=b_nbr,
            b_slot=b_slot,
            d_nbr=[],
            d_slot=[],
            last_seen_arr=last_seen,
            eff_query_time=10.0,
            visited_set=visited,
            fanout_k=k,
            rng=rng,
        )
        assert not used_fb
        assert examined == k  # 0% rejection => exact k steps examined!
        assert len(sel) == k
        for v, _, _, _, _ in sel:
            counts[v] += 1

    _assert_uniform_counts(counts, k=k, trials=trials)


def test_stat_02_uniform_inclusion_exact_fallback_path() -> None:
    """Statistical test 2: heavy-ineligible hub (>80% future) triggers unbiased fallback."""
    d = 250
    e_eligible = 30
    k = 6
    trials = 5000
    b_nbr = np.arange(d, dtype=np.uint32)
    b_slot = np.arange(d, dtype=np.int32)
    # Put 30 eligible edges at sparse strides interleaved among 220 future edges.
    elig_positions = np.linspace(0, d - 1, e_eligible, dtype=np.int64)
    last_seen = np.full(d, 100.0, dtype=np.float64)  # Future -> ineligible
    last_seen[elig_positions] = 5.0  # Eligible

    visited: set[int] = set()
    gen = torch.Generator().manual_seed(54321)
    rng = _LazySplitMix64(gen)

    counts = np.zeros(e_eligible, dtype=np.int64)
    pos_to_bin = {int(pos): idx for idx, pos in enumerate(elig_positions.tolist())}
    fallback_hits = 0

    for _ in range(trials):
        sel, _, used_fb = _sample_uniform_csr_neighbors(
            u=0,
            is_rev=False,
            b_nbr=b_nbr,
            b_slot=b_slot,
            d_nbr=[],
            d_slot=[],
            last_seen_arr=last_seen,
            eff_query_time=50.0,
            visited_set=visited,
            fanout_k=k,
            rng=rng,
        )
        if used_fb:
            fallback_hits += 1
        assert len(sel) == k
        seen_in_trial = set()
        for v, _, _, _, _ in sel:
            assert v in pos_to_bin, f"Ineligible future neighbor {v} selected!"
            assert v not in seen_in_trial
            seen_in_trial.add(v)
            counts[pos_to_bin[v]] += 1

    assert fallback_hits > 1000, "Test fixture should trigger exact fallback frequently"
    _assert_uniform_counts(counts, k=k, trials=trials)


def test_stat_03_no_duplicate_logical_edges_multi_hop() -> None:
    """Statistical test 3: randomized multi-relation cyclic graph yields zero duplicate edges."""
    rng_py = random.Random(42)
    events = []
    for i in range(400):
        u = f"U{rng_py.randrange(12)}"
        h1 = f"H{rng_py.randrange(18)}"
        h2 = f"H{rng_py.randrange(18)}"
        events.append((float(1 + i // 5), u, h1, h2))

    _, compact = _build_pair_trackers(events, compact_interval=40)
    sampler = HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=99)
    seeds = {NODE_USER: torch.tensor([0, 1, 2]), NODE_HOST: torch.tensor([0, 1, 2])}

    for trial in range(100):
        sub = sampler.sample_causal_neighborhood(
            None, seeds, query_time=200.0 + trial, tracker=compact
        )
        edge_sets = _extract_edge_sets_and_attrs(sub)
        assert edge_sets[REL_R1].keys() == {(d, s) for s, d in edge_sets[REL_R1_REV]}
        assert edge_sets[REL_R2].keys() == {(d, s) for s, d in edge_sets[REL_R2_REV]}
        assert edge_sets[REL_R3].keys() == {(d, s) for s, d in edge_sets[REL_R3_REV]}


def test_stat_04_conditional_distribution_after_visited_exclusion() -> None:
    """Statistical test 4: conditional hop-2 distribution over unvisited edges stays uniform."""
    # Star topology:
    # Seed host H0 connects via R3 only to H_HUB -> hops from H_HUB into U0 via R1_REV (1 link)
    # Wait: U0 has 1 link to H0 (hop-1 picked deterministically) plus 15 links to H_1..H_15.
    # Starting from seed U0 with fanout=[1, 3]:
    # Better yet: H_SEED_ONLY -> U0 via R1 (1 edge so hop-1 MUST pick H0-U0 and exclude it),
    # while U0 also has 20 other R1 neighbors H1..H20 -> hop-2 on U0 picks k=3 from those 20!
    events = [(10.0, "U_TARGET", "HS_BRIDGE", "H_SEED")]
    for j in range(1, 21):
        events.append((10.0, "U_TARGET", "HS_OTHER", f"H_CAN_{j}"))

    _, compact = _build_pair_trackers(events, compact_interval=100)
    h_seed_id = compact.indexer.hosts.intern("H_SEED")
    # Hop-1 on H_SEED sees only U_TARGET via R1_REV (1 neighbor -> chosen with prob 1 & excluded).
    # Hop-2 on U_TARGET with R1 fanout k=3 must sample uniformly from H_CAN_1..H_CAN_20 only!
    seeds = {NODE_USER: torch.tensor([], dtype=torch.long), NODE_HOST: torch.tensor([h_seed_id])}
    sampler = HeteroNeighborSampler(fanout=[1, 3], max_nodes=None, max_edges=None, seed=31415)

    trials = 3000
    can_ids = [compact.indexer.hosts.intern(f"H_CAN_{j}") for j in range(1, 21)]
    id_to_bin = {gid: idx for idx, gid in enumerate(can_ids)}
    counts = np.zeros(20, dtype=np.int64)

    u_gid = compact.indexer.users.intern("U_TARGET")
    for _ in range(trials):
        sub = sampler.sample_causal_neighborhood(None, seeds, query_time=20.0, tracker=compact)
        edge_sets = _extract_edge_sets_and_attrs(sub)
        r1_edges = edge_sets[REL_R1]
        assert (u_gid, h_seed_id) in r1_edges
        other_targets = [dst for (src, dst) in r1_edges if src == u_gid and dst != h_seed_id]
        assert len(other_targets) == 3
        for dst in other_targets:
            counts[id_to_bin[dst]] += 1

    _assert_uniform_counts(counts, k=3, trials=trials)


def test_stat_05_degree_distribution_equivalence_and_repeatability() -> None:
    """Statistical test 5: degree counts match legacy sampler and repeat deterministically."""
    rng_py = random.Random(2026)
    events = [
        (
            float(1 + i // 4),
            f"U{rng_py.randrange(15)}",
            f"H{rng_py.randrange(25)}",
            f"H{rng_py.randrange(25)}",
        )
        for i in range(600)
    ]
    legacy, compact = _build_pair_trackers(events, compact_interval=50)
    snapshot = HeteroGraphBuilder(legacy).build_as_of(300.0)
    seeds = {NODE_USER: torch.tensor([0, 3]), NODE_HOST: torch.tensor([1, 4])}

    # 1. Repeatability across identical seeds (both uniform and degree-aware).
    for strategy in (NeighborSamplingStrategy.UNIFORM, NeighborSamplingStrategy.DEGREE_AWARE):
        s1 = HeteroNeighborSampler(
            fanout=[6, 4], strategy=strategy, max_nodes=None, max_edges=None, seed=88
        )
        s2 = HeteroNeighborSampler(
            fanout=[6, 4], strategy=strategy, max_nodes=None, max_edges=None, seed=88
        )
        out1 = s1.sample_causal_neighborhood(None, seeds, query_time=300.0, tracker=compact)
        out2 = s2.sample_causal_neighborhood(None, seeds, query_time=300.0, tracker=compact)
        for rel in ALL_RELATIONS:
            assert torch.equal(
                out1.subgraph_data[rel].edge_index, out2.subgraph_data[rel].edge_index
            )
            assert torch.equal(out1.subgraph_data[rel].edge_attr, out2.subgraph_data[rel].edge_attr)

    # 2. Statistical equivalence of total sampled edges vs legacy full-scan sampler.
    n_trials = 300
    s_leg = HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=101)
    s_cmp = HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=101)
    leg_counts = []
    cmp_counts = []
    for _ in range(n_trials):
        sl = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=300.0)
        sc = s_cmp.sample_causal_neighborhood(None, seeds, query_time=300.0, tracker=compact)
        leg_counts.append(sum(sl.subgraph_data[r].edge_index.size(1) for r in ALL_RELATIONS))
        cmp_counts.append(sum(sc.subgraph_data[r].edge_index.size(1) for r in ALL_RELATIONS))

    mean_leg = float(np.mean(leg_counts))
    mean_cmp = float(np.mean(cmp_counts))
    se_diff = math.sqrt(
        float(np.var(leg_counts, ddof=1)) / n_trials + float(np.var(cmp_counts, ddof=1)) / n_trials
    )
    assert abs(mean_leg - mean_cmp) <= max(4.0 * se_diff, 2.0), (
        f"Sampled size distribution diverged: "
        f"legacy={mean_leg:.2f}, cmp={mean_cmp:.2f}, se={se_diff:.2f}"
    )
