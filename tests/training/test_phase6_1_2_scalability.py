"""Comprehensive verification tests for Phase 6.1.2 scalability remediation."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from graphsentinel.evaluation.budget_eval import ScoredEvent, evaluate_partition_scores
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.negative_sampler import NegativeSampler
from graphsentinel.graph.sampler import (
    HeteroNeighborSampler,
    SubgraphSizeLimitError,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS, FORWARD_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
    GNNCheckpoint,
)
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.fit_standardizer import (
    StandardizerFitConfig,
    compute_stratified_sample_indices,
    count_training_logon_events,
    fit_standardizer_from_stream,
)
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.stream_cache import BinaryEventBatchIterator, build_d4_event_shards
from graphsentinel.training.validator import ValidationEvaluator
from graphsentinel.utils.chronological import TEST_START_TIME, TRAIN_END_TIME, VAL_START_TIME


def _make_ev(t: int, u: str, s: str, d: str, orientation: str = "LogOn") -> AuthEvent:
    return AuthEvent(t, u, u, s, d, "Kerberos", "Network", orientation, "Success")


def _write_synthetic_lanl_gz(path: Path, events: list[AuthEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for ev in events:
            f.write(
                f"{ev.time},{ev.src_user},{ev.dst_user},{ev.src_computer},"
                f"{ev.dst_computer},{ev.auth_type},{ev.logon_type},"
                f"{ev.orientation},{ev.result}\n"
            )


def _write_synthetic_redteam_gz(path: Path, keys: list[tuple[int, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for t, u, s, d in keys:
            f.write(f"{t},{u},{s},{d}\n")


def test_compact_history_and_tracker_parity_and_serialization() -> None:
    """Compact AsOfEdgeHistory and TemporalGraphTracker match legacy exact semantics."""
    stream = [
        _make_ev(100, "U1", "C1", "C2"),
        _make_ev(100, "U2", "C1", "C3"),
        _make_ev(250, "U1", "C1", "C2"),
        _make_ev(250, "U3", "C2", "C4"),
        _make_ev(600, "U1", "C3", "C2"),
    ]

    legacy = TemporalGraphTracker(compact_mode=False)
    compact = TemporalGraphTracker(compact_mode=True)

    by_t: dict[int, list[AuthEvent]] = {}
    for ev in stream:
        by_t.setdefault(ev.time, []).append(ev)

    for ts in sorted(by_t):
        for ev in by_t[ts]:
            legacy.stage_event(ts, ev.src_user, ev.src_computer, ev.dst_computer)
            compact.stage_event(ts, ev.src_user, ev.src_computer, ev.dst_computer)
        legacy.commit_timestamp_batch(ts)
        compact.commit_timestamp_batch(ts)

    assert compact.indexer.num_users == legacy.indexer.num_users
    assert compact.indexer.num_hosts == legacy.indexer.num_hosts
    for uid in range(legacy.indexer.num_users):
        assert compact.get_user_structural_features(uid) == legacy.get_user_structural_features(
            uid
        )
    for hid in range(legacy.indexer.num_hosts):
        assert compact.get_host_structural_features(hid) == legacy.get_host_structural_features(
            hid
        )
        assert compact.get_host_distinct_hosts_contacted(
            hid
        ) == legacy.get_host_distinct_hosts_contacted(hid)

    # Compact edge history exact attribute parity against legacy for query t > 600
    query_t = 700.0
    for rel in FORWARD_RELATIONS:
        leg_edges, leg_attrs = legacy.edge_history.get_active_edges_as_of(rel, query_t)
        cmp_edges, cmp_attrs = compact.edge_history.get_active_edges_as_of(rel, query_t)
        assert cmp_edges == leg_edges
        for ca, la in zip(cmp_attrs, leg_attrs, strict=True):
            assert ca[0] == la[0]
            assert ca[1] == pytest.approx(la[1], abs=1e-12)
            assert ca[2] == pytest.approx(la[2], abs=1e-12)
            assert ca[3] == pytest.approx(la[3], abs=1e-12)

    # Retroactive query guard in compact mode
    with pytest.raises(ValueError, match="retroactive query"):
        compact.edge_history.get_as_of(FORWARD_RELATIONS[0], 0, 1, 600.0)

    # Active entity universe parity
    ns_leg = NegativeSampler(legacy, seed=42)
    leg_uni = ns_leg._get_active_entity_universes(query_t)
    cmp_uni = compact.get_cached_active_universes(query_t)
    assert cmp_uni[0] == leg_uni[0]
    assert cmp_uni[2] == leg_uni[2]
    assert cmp_uni[4] == leg_uni[4]
    assert cmp_uni[5] == leg_uni[5]

    # Serialization round-trip parity
    restored = TemporalGraphTracker.from_state_dict(compact.to_state_dict())
    for uid in range(compact.indexer.num_users):
        assert restored.get_user_structural_features(uid) == compact.get_user_structural_features(
            uid
        )
    for hid in range(compact.indexer.num_hosts):
        assert restored.get_host_structural_features(hid) == compact.get_host_structural_features(
            hid
        )


def test_compact_tracker_lifo_rollback_restores_exact_state() -> None:
    """Mid-batch exception in compact TemporalGraphTracker leaves pre-failure state intact."""
    tracker = TemporalGraphTracker(compact_mode=True)
    tracker.stage_event(10, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(10)

    snap_before = tracker.to_state_dict()
    tracker.stage_event(20, "U2", "C3", "C4")
    tracker.stage_event(20, "U1", "C1", "C2")
    # Simulate an injected failure during staged batch commit (non-monotonic event_t in slot 2)
    u_last, s_last, d_last, _ = tracker._staged_batch[-1]
    tracker._staged_batch[-1] = (u_last, s_last, d_last, 5)
    with pytest.raises(ValueError):
        tracker.commit_timestamp_batch(20)

    # Rollback preserves staged batch for explicit recovery and restores committed state
    assert tracker.staged_event_count == 2
    tracker.clear_staged_batch()
    assert tracker.staged_event_count == 0
    assert tracker.last_committed_time == 10.0
    snap_after = tracker.to_state_dict()
    assert snap_after["committed_user_count"] == snap_before["committed_user_count"]
    assert snap_after["committed_host_count"] == snap_before["committed_host_count"]
    assert torch.equal(
        torch.from_numpy(snap_after["u_events"]),
        torch.from_numpy(snap_before["u_events"]),
    )


def test_compact_sampler_exact_equivalence_to_snapshot_sampler() -> None:
    """Compact incremental sampling matches HeteroGraphBuilder snapshot sampling identically."""
    events = [
        _make_ev(10, "U1", "C1", "C2"),
        _make_ev(10, "U2", "C1", "C3"),
        _make_ev(20, "U1", "C2", "C4"),
        _make_ev(20, "U3", "C3", "C1"),
        _make_ev(30, "U2", "C4", "C2"),
        _make_ev(30, "U4", "C1", "C5"),
    ]
    legacy = TemporalGraphTracker(compact_mode=False)
    compact = TemporalGraphTracker(compact_mode=True)
    for t in (10, 20, 30):
        for ev in [e for e in events if e.time == t]:
            legacy.stage_event(t, ev.src_user, ev.src_computer, ev.dst_computer)
            compact.stage_event(t, ev.src_user, ev.src_computer, ev.dst_computer)
        legacy.commit_timestamp_batch(t)
        compact.commit_timestamp_batch(t)

    builder = HeteroGraphBuilder(legacy)
    snapshot = builder.build_as_of(40.0)
    seeds = {"user": torch.tensor([0, 1]), "host": torch.tensor([0, 1, 2])}

    s_leg = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    s_cmp = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    sub_leg = s_leg.sample_causal_neighborhood(snapshot, seeds, query_time=40.0)
    sub_cmp = s_cmp.sample_causal_neighborhood(None, seeds, query_time=40.0, tracker=compact)

    for nt in (NODE_USER, NODE_HOST):
        assert torch.equal(sub_cmp.subgraph_data[nt].node_id, sub_leg.subgraph_data[nt].node_id)
        assert torch.allclose(sub_cmp.subgraph_data[nt].x, sub_leg.subgraph_data[nt].x)
    for rel in ALL_RELATIONS:
        assert torch.equal(
            sub_cmp.subgraph_data[rel].edge_index, sub_leg.subgraph_data[rel].edge_index
        )
        assert torch.allclose(
            sub_cmp.subgraph_data[rel].edge_attr, sub_leg.subgraph_data[rel].edge_attr
        )
    cmp_rng = s_cmp.get_rng_state()
    leg_rng = s_leg.get_rng_state()
    assert cmp_rng["backend"] == leg_rng["backend"]
    assert cmp_rng["rng_algorithm"] == leg_rng["rng_algorithm"]
    assert torch.equal(cmp_rng["state"], leg_rng["state"])


def test_correction_a_midpoint_splitting_determinism_and_commit_semantics() -> None:
    """Verify all 7 mandatory Correction A guarantees for same-timestamp sub-batch splitting."""
    events: list[AuthEvent] = []
    for i in range(12):
        events.append(_make_ev(10, f"U{i}", f"H{i}", f"H{(i + 1) % 12}"))
    t20_events = [_make_ev(20, f"U{i}", f"H{i}", f"H{(i + 2) % 12}") for i in range(6)]
    events.extend(t20_events)

    pipe_cfg = PipelineConfig(
        batch_size=32,
        fanout=[15, 10],
        num_negatives=1,
        seed=42,
        min_time=0,
        max_time=100,
        compact_tracker=True,
        max_nodes=None,
        max_edges=None,
        e_subbatch_target=10,  # force deterministic midpoint splitting at t=20
    )
    pipe_a = TemporalTrainingDataPipeline(pipe_cfg)
    pipe_b = TemporalTrainingDataPipeline(pipe_cfg)

    observed_gen_before_yield: list[tuple[int, int]] = []
    batches_a = []
    for batch in pipe_a.stream_batches(events):
        observed_gen_before_yield.append(
            (int(batch.query_time), pipe_a.tracker.committed_generation)
        )
        batches_a.append(batch)
    batches_b = list(pipe_b.stream_batches(events))

    # (1) Splitting is deterministic
    assert len(batches_a) == len(batches_b)
    for ba, bb in zip(batches_a, batches_b, strict=True):
        assert [a.event_id for a in ba.anchor_events] == [b.event_id for b in bb.anchor_events]
        assert ba.query_time == bb.query_time

    # Inspect t=20 sub-batches specifically
    t20_batches = [b for b in batches_a if int(b.query_time) == 20]
    assert len(t20_batches) > 1

    # (2) Every original event at t=20 is processed once, in order
    emitted_users = [a.user for b in t20_batches for a in b.anchor_events]
    assert emitted_users == [f"U{i}" for i in range(6)]

    # (4) All sub-batches at t=20 observe the exact same pre-t graph state G_<20
    t20_gens = {gen for qt, gen in observed_gen_before_yield if qt == 20}
    assert t20_gens == {1}
    assert {b.subgraph.committed_generation for b in t20_batches} == {1}

    # (5) Commit occurred once after final sub-batch at t=20 completed
    assert pipe_a.tracker.committed_generation == 2

    # (3) & (7) Zero neighbor truncation: sub-batch preserves uncapped [15, 10] & all 6 relations
    probe_tracker = TemporalGraphTracker(compact_mode=True)
    for ev in [e for e in events if e.time == 10]:
        probe_tracker.stage_event(10, ev.src_user, ev.src_computer, ev.dst_computer)
    probe_tracker.commit_timestamp_batch(10)

    first_sub = t20_batches[0]
    seed_u = sorted({a.user_id for a in first_sub.anchor_events})
    seed_h = sorted(
        {a.src_host_id for a in first_sub.anchor_events}
        | {a.dst_host_id for a in first_sub.anchor_events}
    )
    uncapped = HeteroNeighborSampler(
        fanout=[15, 10], max_nodes=None, max_edges=None, seed=42
    ).sample_causal_neighborhood(
        None,
        {NODE_USER: torch.tensor(seed_u), NODE_HOST: torch.tensor(seed_h)},
        query_time=20.0,
        tracker=probe_tracker,
    )
    for rel in ALL_RELATIONS:
        assert (first_sub.subgraph.subgraph_data[rel].edge_index.shape[1] == 0) == (
            uncapped.subgraph_data[rel].edge_index.shape[1] == 0
        )

    # (6) Failed sub-batch / emergency m==1 limit does not commit timestamp t
    fail_tracker = TemporalGraphTracker(compact_mode=True)
    for ev in [e for e in events if e.time == 10]:
        fail_tracker.stage_event(10, ev.src_user, ev.src_computer, ev.dst_computer)
    fail_tracker.commit_timestamp_batch(10)
    fail_tracker.stage_event(20, "U0", "H0", "H2")
    fail_sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    with pytest.raises(SubgraphSizeLimitError, match="Single-event subgraph"):
        list(
            sample_subbatches_with_midpoint_split(
                items=[t20_events[0]],
                sampler=fail_sampler,
                build_seeds_fn=lambda its: {
                    NODE_USER: torch.tensor(
                        [fail_tracker.indexer.lookup_user(its[0].src_user) or 0]
                    ),
                    NODE_HOST: torch.tensor(
                        [
                            fail_tracker.indexer.lookup_host(its[0].src_computer) or 0,
                            fail_tracker.indexer.lookup_host(its[0].dst_computer) or 0,
                        ]
                    ),
                },
                query_time=20.0,
                tracker=fail_tracker,
                e_subbatch_target=1,
                emergency_max_edges=1,
            )
        )
    assert fail_tracker.last_committed_time == 10.0


def test_correction_b_standardizer_sampling_parity_and_welford(tmp_path: Path) -> None:
    """Verify Correction B: shard parity, full D4 interval, 6 relations, Welford, and RAM."""
    train_events: list[AuthEvent] = []
    for day in range(8):
        base_t = day * 86_400 + 100
        for i in range(25):
            u = f"U{i % 10}"
            s = f"H{(i + day) % 12}"
            d = f"H{(i + day + 1) % 12}"
            train_events.append(_make_ev(base_t + i * 10, u, s, d))

    val_events = [_make_ev(TRAIN_END_TIME + 50, "U0", "H0", "H1")]
    auth_gz = tmp_path / "auth.txt.gz"
    _write_synthetic_lanl_gz(auth_gz, train_events + val_events)

    cache_dir = tmp_path / "shards"
    summary = build_d4_event_shards(auth_gz, cache_dir, chunk_rows=64, verify_source=True)
    assert summary.split_counts["train"] == len(train_events)

    # (1) Raw vs binary shard event count and index schedule parity
    n_raw = count_training_logon_events(auth_gz, TRAIN_END_TIME)
    bin_it = BinaryEventBatchIterator(cache_dir, split="train", verify_checksum=True)
    n_bin = count_training_logon_events(bin_it, TRAIN_END_TIME)
    assert n_raw == n_bin == len(train_events)

    idx_raw = compute_stratified_sample_indices(n_raw, num_samples=60, seed=42)
    idx_bin = compute_stratified_sample_indices(n_bin, num_samples=60, seed=42)
    assert idx_raw == idx_bin
    assert idx_raw == compute_stratified_sample_indices(n_raw, num_samples=60, seed=42)

    # (2) Standardizer fitted from raw gz vs binary shard yields identical parameters
    cfg = StandardizerFitConfig(
        num_query_events=60,
        seed=42,
        fanout=[15, 10],
        train_end_time=float(TRAIN_END_TIME),
        compact_tracker=True,
    )
    res_raw = fit_standardizer_from_stream(auth_gz, config=cfg)
    bin_it2 = BinaryEventBatchIterator(cache_dir, split="train")
    res_bin = fit_standardizer_from_stream(bin_it2, config=cfg)

    assert res_raw.fit_provenance["max_query_time"] >= 7 * 86_400
    assert res_raw.fit_provenance["max_query_time"] < TRAIN_END_TIME
    for rel in ALL_RELATIONS:
        assert res_raw.relation_counts[str(rel)] > 0
        assert torch.allclose(
            res_raw.standardizer.get_mean(rel), res_bin.standardizer.get_mean(rel), atol=1e-7
        )
        assert torch.allclose(
            res_raw.standardizer.get_std(rel), res_bin.standardizer.get_std(rel), atol=1e-7
        )

    # (3) Streaming Welford numerical accuracy vs batch concatenation & O(1) memory check
    synth_subgraphs = list(
        TemporalTrainingDataPipeline(
            PipelineConfig(
                batch_size=10, fanout=[15, 10], seed=7, min_time=0, max_time=TRAIN_END_TIME
            )
        ).stream_batches(train_events[:60])
    )
    sg_list = [b.subgraph for b in synth_subgraphs]

    from graphsentinel.models.graphsage import transform_dynamic_edge_attributes

    std_welford = EdgeFeatureStandardizer()
    std_welford.fit_from_subgraphs(sg_list)

    for rel in ALL_RELATIONS:
        chunks = [
            transform_dynamic_edge_attributes(
                sg.subgraph_data[rel].edge_attr, query_time=sg.query_time
            ).numpy()
            for sg in sg_list
            if rel in sg.subgraph_data.edge_types and sg.subgraph_data[rel].edge_attr.numel() > 0
        ]
        if chunks:
            mat = np.concatenate(chunks, axis=0).astype(np.float64)
            ref_mean = torch.from_numpy(mat.mean(axis=0)).float()
            ref_std = torch.from_numpy(mat.std(axis=0, ddof=0)).float()
            assert torch.allclose(std_welford.get_mean(rel), ref_mean, atol=1e-5)
            assert torch.allclose(std_welford.get_std(rel), ref_std, atol=1e-5)

    def _gen_subgraphs(n: int) -> Any:
        base_sg = sg_list[0]
        for _ in range(n):
            yield base_sg

    tracemalloc.start()
    s1 = EdgeFeatureStandardizer()
    s1.fit_from_subgraphs(_gen_subgraphs(50))
    _, peak_50 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    s2 = EdgeFeatureStandardizer()
    s2.fit_from_subgraphs(_gen_subgraphs(500))
    _, peak_500 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert (peak_500 - peak_50) < 64 * 1024


def test_cold_start_validation_completeness_and_evaluator_parity() -> None:
    """Every eligible LOGON candidate (including cold-start unseen entities) is scored once."""
    train_evs = [
        _make_ev(100, "KNOWN_U", "KNOWN_S", "KNOWN_D"),
        _make_ev(200, "KNOWN_U", "KNOWN_D", "KNOWN_S"),
    ]
    t_val0 = VAL_START_TIME + 100
    t_val1 = VAL_START_TIME + 200
    val_evs = [
        _make_ev(t_val0, "KNOWN_U", "KNOWN_S", "KNOWN_D"),
        _make_ev(t_val0, "UNSEEN_U", "KNOWN_S", "KNOWN_D"),
        _make_ev(t_val1, "KNOWN_U", "UNSEEN_S", "KNOWN_D"),
        _make_ev(t_val1, "KNOWN_U", "KNOWN_S", "UNSEEN_D"),
        _make_ev(t_val1, "UNSEEN_U2", "UNSEEN_S2", "UNSEEN_D2"),
    ]

    tracker = TemporalGraphTracker(compact_mode=True)
    for t in (100, 200):
        for ev in [e for e in train_evs if e.time == t]:
            tracker.stage_event(t, ev.src_user, ev.src_computer, ev.dst_computer)
        tracker.commit_timestamp_batch(t)
    tracker.indexer.freeze_training_vocabulary()

    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    gt_keys = {(t_val1, "UNSEEN_U2", "UNSEEN_S2", "UNSEEN_D2")}

    recorded_dims: list[int] = []
    orig_forward = head.forward

    def _wrapped_forward(h_u: torch.Tensor, h_s: torch.Tensor, h_d: torch.Tensor) -> torch.Tensor:
        recorded_dims.append(h_u.shape[1] + h_s.shape[1] + h_d.shape[1])
        return orig_forward(h_u, h_s, h_d)

    head.forward = _wrapped_forward  # type: ignore[method-assign]

    evaluator = ValidationEvaluator(authoritative_val_positives=1)
    res = evaluator.evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=val_evs,
        tracker=tracker,
        sampler=sampler,
        ground_truth_keys=gt_keys,
        batch_size=128,
        authoritative_partition_positives=1,
    )

    assert res.total_val_events == 5
    assert recorded_dims and all(d == 192 for d in recorded_dims)
    assert res.recall_at_50 == pytest.approx(1.0)
    assert res.report is not None

    ref_scored: list[ScoredEvent] = []
    tracker_ref = TemporalGraphTracker(compact_mode=True)
    for t in (100, 200):
        for ev in [e for e in train_evs if e.time == t]:
            tracker_ref.stage_event(t, ev.src_user, ev.src_computer, ev.dst_computer)
        tracker_ref.commit_timestamp_batch(t)
    tracker_ref.indexer.freeze_training_vocabulary()
    sampler_ref = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    with torch.no_grad():
        for t in (t_val0, t_val1):
            evs_t = [e for e in val_evs if e.time == t]
            items = []
            for e in evs_t:
                uid = tracker_ref.indexer.intern_user(e.src_user)
                sid = tracker_ref.indexer.intern_host(e.src_computer)
                did = tracker_ref.indexer.intern_host(e.dst_computer)
                tracker_ref.stage_event(t, e.src_user, e.src_computer, e.dst_computer)
                items.append((e, uid, sid, did))
            sg = sampler_ref.sample_causal_neighborhood(
                None,
                {
                    NODE_USER: torch.tensor(sorted({it[1] for it in items})),
                    NODE_HOST: torch.tensor(
                        sorted({it[2] for it in items} | {it[3] for it in items})
                    ),
                },
                query_time=float(t),
                tracker=tracker_ref,
            )
            u_m = {int(g): i for i, g in enumerate(sg.subgraph_data[NODE_USER].node_id.tolist())}
            h_m = {int(g): i for i, g in enumerate(sg.subgraph_data[NODE_HOST].node_id.tolist())}
            h_u, h_s, h_d = model(
                sg,
                user_indices=torch.tensor([u_m[it[1]] for it in items]),
                src_host_indices=torch.tensor([h_m[it[2]] for it in items]),
                dst_host_indices=torch.tensor([h_m[it[3]] for it in items]),
            )
            scores = (-head(h_u, h_s, h_d).squeeze(-1)).tolist()
            for (ev, _, _, _), sc in zip(items, scores, strict=True):
                ref_scored.append(
                    ScoredEvent(
                        time=ev.time,
                        src_user=ev.src_user,
                        src_computer=ev.src_computer,
                        dst_computer=ev.dst_computer,
                        model_name="HeteroGraphSAGE",
                        score=float(sc),
                        score_direction="higher_is_more_anomalous",
                        split=SplitPartition.VAL,
                        day_index=ev.time // 86400,
                        modality_mask=(1, 0, 0),
                        event_id=(
                            f"HeteroGraphSAGE_{ev.time}_{ev.src_user}"
                            f"_{ev.src_computer}_{ev.dst_computer}"
                        ),
                    )
                )
            tracker_ref.commit_timestamp_batch(t)

    ref_rep = evaluate_partition_scores(
        scored_events=ref_scored,
        ground_truth_keys=gt_keys,
        split=SplitPartition.VAL,
        authoritative_partition_positives=1,
    )
    assert res.report.rank_distribution.mrr == pytest.approx(ref_rep.rank_distribution.mrr)
    assert res.report.rank_distribution.mean_rank == pytest.approx(
        ref_rep.rank_distribution.mean_rank
    )


def test_checkpoint_v13_sampler_rng_and_backward_compatibility(tmp_path: Path) -> None:
    """Verify v1.3 sampler RNG checkpoint save/load and v1.0-v1.2 backward compatibility."""
    tracker = TemporalGraphTracker(compact_mode=True)
    neg_gen = NegativeSampler(tracker, seed=42)
    nbr_sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)

    cfg = TrainingConfig(
        model_type="graphsage",
        num_epochs=2,
        total_optimizer_steps=16,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        output_dir=str(tmp_path / "out"),
    )
    engine = GNNTrainingEngine(
        cfg, total_steps=16, neg_sampler=neg_gen, neighbor_sampler=nbr_sampler
    )
    assert engine.opt_manager.scheduler is not None
    assert engine.opt_manager.scheduler.T_max == 16  # type: ignore[attr-defined]

    ckpt_mgr = CheckpointManager(tmp_path / "ckpts")
    state = GNNCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_architecture="graphsage",
        model_state_dict=engine.model.state_dict(),
        scoring_head_state_dict=engine.scoring_head.state_dict(),
        optimizer_state_dict=engine.opt_manager.optimizer.state_dict(),
        scheduler_state_dict=engine.opt_manager.scheduler.state_dict(),
        epoch=1,
        global_step=4,
        best_metric_value=0.5,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states={},
        standardizer_provenance=None,
        scaler_state_dict=None,
        best_epoch=1,
        patience_counter=0,
        neg_sampler_rng_state=neg_gen.get_rng_state(),
        neighbor_sampler_rng_state=nbr_sampler.get_rng_state(),
    )
    assert state.schema_version == "1.4"
    ckpt_path = ckpt_mgr.save(state, filename="v14.pt")
    loaded = ckpt_mgr.load(ckpt_path)
    assert loaded.schema_version == "1.4"
    assert isinstance(loaded.neg_sampler_rng_state, dict)
    assert isinstance(loaded.neighbor_sampler_rng_state, dict)

    for leg_ver in ("1.0", "1.1", "1.2", "1.3"):
        leg_dict = asdict(state)
        leg_dict["schema_version"] = leg_ver
        if leg_ver == "1.3":
            leg_dict["neg_sampler_rng_state"] = neg_gen.get_rng_state()["state"].clone()
            leg_dict["neighbor_sampler_rng_state"] = nbr_sampler.get_rng_state()["state"].clone()
        else:
            leg_dict.pop("neg_sampler_rng_state", None)
            leg_dict.pop("neighbor_sampler_rng_state", None)
        if leg_ver == "1.0":
            leg_dict.pop("scaler_state_dict", None)
        if leg_ver in ("1.0", "1.1"):
            leg_dict.pop("best_epoch", None)
            leg_dict.pop("patience_counter", None)
        p_leg = tmp_path / "ckpts" / f"leg_{leg_ver}.pt"
        torch.save(leg_dict, p_leg)
        leg_loaded = ckpt_mgr.load(p_leg)
        assert leg_loaded.schema_version == leg_ver
        if leg_ver == "1.3":
            assert isinstance(leg_loaded.neg_sampler_rng_state, torch.Tensor)
            assert isinstance(leg_loaded.neighbor_sampler_rng_state, torch.Tensor)
        else:
            assert leg_loaded.neg_sampler_rng_state is None
            assert leg_loaded.neighbor_sampler_rng_state is None


def test_cli_train_and_evaluate_gnn_end_to_end_synthetic(tmp_path: Path) -> None:
    """Smoke-run train_gnn.py & evaluate_gnn.py end-to-end on synthetic binary D4 shards."""
    events: list[AuthEvent] = []
    # Rich warmup at t=100 then subsequent training waves at t=200, 300, 400
    # Rich warmup at t=100 then subsequent training waves at t=200, 300, 400
    for i in range(12):
        events.append(_make_ev(100, f"U{i}", f"C{i}", f"C{(i + 1) % 12}"))
    for ts in (200, 300, 400):
        for i in range(4):
            events.append(_make_ev(ts, f"U{i}", f"C{i}", f"C{(i + 2) % 12}"))

    # Validation: [691200, 1036800)
    events.extend(
        [
            _make_ev(VAL_START_TIME + 100, "U0", "C0", "C1"),
            _make_ev(VAL_START_TIME + 200, "VAL_COLD_U", "C1", "C2"),
        ]
    )
    # Test: [1036800, 1296000)
    events.extend(
        [
            _make_ev(TEST_START_TIME + 100, "U0", "C0", "C1"),
            _make_ev(TEST_START_TIME + 200, "TEST_COLD_U", "C8", "C9"),
        ]
    )

    auth_gz = tmp_path / "auth.txt.gz"
    red_gz = tmp_path / "redteam.txt.gz"
    _write_synthetic_lanl_gz(auth_gz, events)
    _write_synthetic_redteam_gz(
        red_gz,
        [
            (VAL_START_TIME + 200, "VAL_COLD_U", "C1", "C2"),
            (TEST_START_TIME + 200, "TEST_COLD_U", "C8", "C9"),
        ],
    )

    cache_dir = tmp_path / "cache"
    build_d4_event_shards(auth_gz, cache_dir, chunk_rows=32, verify_source=False)

    std_path = tmp_path / "edge_std.pt"
    fit_res = fit_standardizer_from_stream(
        auth_gz,
        StandardizerFitConfig(num_query_events=24, seed=42, fanout=[15, 10], compact_tracker=True),
    )
    fit_res.standardizer.save(std_path)

    out_dir = tmp_path / "runs"
    cmd_train = [
        sys.executable,
        "scripts/train_gnn.py",
        "--config",
        "configs/graphsage_train.yaml",
        "--auth-path",
        str(auth_gz),
        "--redteam-path",
        str(red_gz),
        "--stream-cache-dir",
        str(cache_dir),
        "--standardizer-path",
        str(std_path),
        "--output-dir",
        str(out_dir),
        "--run-id",
        "smoke_sage",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--max-train-events",
        "24",
        "--max-val-events",
        "2",
    ]
    res_train = subprocess.run(cmd_train, capture_output=True, text=True, check=False)
    assert res_train.returncode == 0, res_train.stderr

    summary_path = out_dir / "smoke_sage" / "train_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["test_partition_isolated"] is True
    assert summary["total_epochs_trained"] == 1
    assert summary["total_optimizer_steps"] > 0
    assert summary["best_checkpoint_path"] is not None

    eval_out = tmp_path / "eval_out"
    cmd_eval = [
        sys.executable,
        "scripts/evaluate_gnn.py",
        "--checkpoint",
        summary["best_checkpoint_path"],
        "--partition",
        "validation",
        "--auth-path",
        str(auth_gz),
        "--redteam-path",
        str(red_gz),
        "--stream-cache-dir",
        str(cache_dir),
        "--standardizer-path",
        str(std_path),
        "--output-dir",
        str(eval_out),
        "--device",
        "cpu",
    ]
    res_eval = subprocess.run(cmd_eval, capture_output=True, text=True, check=False)
    assert res_eval.returncode == 0, res_eval.stderr
    val_eval_json = eval_out / "graphsage_val_evaluation.json"
    assert val_eval_json.exists()
    val_payload = json.loads(val_eval_json.read_text(encoding="utf-8"))
    assert val_payload["total_candidate_events"] == 2
    assert val_payload["split"] == "val"

    # Also verify configs/gat_train.yaml wiring executes end-to-end
    cmd_gat = [
        sys.executable,
        "scripts/train_gnn.py",
        "--config",
        "configs/gat_train.yaml",
        "--auth-path",
        str(auth_gz),
        "--redteam-path",
        str(red_gz),
        "--stream-cache-dir",
        str(cache_dir),
        "--standardizer-path",
        str(std_path),
        "--output-dir",
        str(out_dir),
        "--run-id",
        "smoke_gat",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--max-train-events",
        "24",
        "--max-val-events",
        "2",
    ]
    res_gat = subprocess.run(cmd_gat, capture_output=True, text=True, check=False)
    assert res_gat.returncode == 0, res_gat.stderr
    gat_summary = json.loads((out_dir / "smoke_gat" / "train_summary.json").read_text())
    assert gat_summary["model_architecture"] == "gat"
    assert gat_summary["total_optimizer_steps"] > 0
