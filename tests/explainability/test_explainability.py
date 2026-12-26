"""Synthetic tests for Phase 7.3 causal explainability, attention, and MITRE mapping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from graphsentinel.detection.inference import CheckpointPredictor, TemporalInferenceEngine
from graphsentinel.explainability import (
    UNSUPPORTED_TECHNIQUES,
    AlertExplainer,
    CausalSubgraphExtractor,
    GATAttentionExtractor,
    map_alert_to_mitre,
)
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.rng_state import (
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
    serialize_torch_generator_v14,
)
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CheckpointManager, GNNCheckpoint
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.reproducibility import capture_rng_state
from graphsentinel.training.stream_cache import BinaryEventBatchIterator, build_d4_event_shards
from graphsentinel.utils.chronological import (
    TEST_END_TIME,
    TEST_START_TIME,
    TRAIN_END_TIME,
    time_to_day,
)


def _ev(
    t: int,
    user: str,
    src: str,
    dst: str,
    *,
    logon_type: str = "Network",
    orientation: str = "LogOn",
    result: str = "Success",
) -> AuthEvent:
    return AuthEvent(
        time=t,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type="Kerberos",
        logon_type=logon_type,
        orientation=orientation,
        result=result,
    )


def _format_lanl_line(ev: AuthEvent) -> str:
    return (
        f"{ev.time},{ev.src_user},{ev.dst_user},{ev.src_computer},{ev.dst_computer},"
        f"{ev.auth_type},{ev.logon_type},{ev.orientation},{ev.result}"
    )


def _make_alert_dict(
    *,
    t: int,
    user: str,
    src: str,
    dst: str,
    event_id: str,
    compat: float = -1.5,
    rank: int = 1,
    logon_type: str = "Network",
    orientation: str = "LogOn",
    result: str = "Success",
    stream_seq: int = 0,
    cold_u: bool = False,
    cold_s: bool = False,
    cold_d: bool = False,
) -> dict[str, Any]:
    return {
        "time": t,
        "day_index": time_to_day(t),
        "split": "val" if t >= TRAIN_END_TIME else "train",
        "src_user": user,
        "dst_user": user,
        "src_computer": src,
        "dst_computer": dst,
        "auth_type": "Kerberos",
        "logon_type": logon_type,
        "orientation": orientation,
        "result": result,
        "modality_mask": [1, 1, 1],
        "event_id": event_id,
        "model_name": "HeteroGAT_synthetic",
        "model_architecture": "gat",
        "checkpoint_path": "synthetic.pt",
        "checkpoint_sha256": "0" * 64,
        "checkpoint_schema_version": "1.4",
        "checkpoint_epoch": 1,
        "compatibility_score": float(compat),
        "anomaly_score": float(-compat),
        "score_direction": "higher_is_more_anomalous",
        "stream_seq": stream_seq,
        "line_no": stream_seq + 1,
        "is_cold_start_user": cold_u,
        "is_cold_start_src_host": cold_s,
        "is_cold_start_dst_host": cold_d,
        "rank": rank,
        "in_budgets": [50, 100, 500, 1000],
    }


def _make_fitted_standardizer(train_end_time: float = 691200.0) -> EdgeFeatureStandardizer:
    std = EdgeFeatureStandardizer(train_end_time=train_end_time)
    torch.manual_seed(11)
    for rel in ALL_RELATIONS:
        obs = torch.rand((12, 4), dtype=torch.float32) + 0.1
        std.update(rel, obs, query_time=10.0)
    std.finalize()
    std.eval()
    return std


def _make_synthetic_checkpoint(
    tmp_path: Path,
    *,
    arch: str = "gat",
    seed: int = 17,
) -> tuple[Path, Path]:
    torch.manual_seed(seed)
    std = _make_fitted_standardizer(train_end_time=691200.0)
    std_path = tmp_path / f"edge_standardizer_{arch}.pt"
    std.save(std_path)

    cfg = TrainingConfig(
        model_type=arch,
        hidden_dim=16,
        num_layers=2,
        heads=4,
        head_dim=4 if arch == "gat" else 16,
        dropout=0.1,
        edge_embed_dim=8,
        negative_slope=0.2,
        batch_size=8,
        e_subbatch_target=90_000,
        device="cpu",
        standardizer_path=str(std_path),
        seed=seed,
    )
    if arch == "gat":
        encoder: Any = HeteroGAT(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            head_dim=cfg.head_dim,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            negative_slope=cfg.negative_slope,
            edge_standardizer=std,
        )
    else:
        encoder = HeteroGraphSAGE(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            edge_standardizer=std,
        )
    head = TripartiteEventScoringHead(
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        negative_slope=cfg.negative_slope,
    )
    gen = torch.Generator().manual_seed(seed)
    ckpt = GNNCheckpoint(
        schema_version="1.4",
        model_architecture=arch,
        model_state_dict=encoder.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={"state": {}, "param_groups": []},
        scheduler_state_dict=None,
        epoch=1,
        global_step=10,
        best_metric_value=0.25,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states=capture_rng_state(),
        standardizer_provenance=std.provenance_metadata,
        neg_sampler_rng_state=serialize_torch_generator_v14(
            gen,
            seed=seed,
            backend=TORCH_LEGACY_BACKEND,
            rng_algorithm=TORCH_GENERATOR_ALGORITHM,
        ),
    )
    mgr = CheckpointManager(tmp_path / f"ckpt_{arch}")
    return mgr.save(ckpt, is_best=True), std_path


def _commit_events(tracker: TemporalGraphTracker, events: list[AuthEvent]) -> None:
    grouped: dict[int, list[AuthEvent]] = {}
    for ev in events:
        grouped.setdefault(ev.time, []).append(ev)
    for t in sorted(grouped):
        for ev in grouped[t]:
            tracker.stage_event(
                t=float(t),
                user=ev.src_user,
                src_host=ev.src_computer,
                dst_host=ev.dst_computer,
            )
        tracker.commit_timestamp_batch(float(t))


def test_causal_subgraph_no_future_leakage_and_same_timestamp_atomicity() -> None:
    """Events at t' >= t_alert must never enter G_<t, and alerts sharing t see identical G_<t."""
    stream_events = [
        _ev(100, "U1@DOM1", "C1", "C2"),
        _ev(200, "U1@DOM1", "C1", "C3"),  # Same timestamp as BOTH alerts below
        _ev(200, "U2@DOM1", "C4", "C5"),
        _ev(250, "U1@DOM1", "C2", "C9"),  # Strictly future relative to t=200
    ]
    alerts = [
        _make_alert_dict(
            t=200, user="U1@DOM1", src="C1", dst="C3", event_id="ev_t200_a", stream_seq=0
        ),
        _make_alert_dict(
            t=200, user="U2@DOM1", src="C4", dst="C5", event_id="ev_t200_b", stream_seq=1
        ),
        _make_alert_dict(
            t=260, user="U1@DOM1", src="C1", dst="C9", event_id="ev_t260", stream_seq=2
        ),
    ]
    bundle = AlertExplainer().explain(alerts, replay_source=stream_events)
    assert len(bundle.explanations) == 3

    exp_a, exp_b, exp_c = bundle.explanations
    # Neither t=200 alert sees C1->C3 or C4->C5 committed at t=200, nor C2->C9 at t=250.
    for exp in (exp_a, exp_b):
        edges = exp.causal_graph_context.edges
        assert all(edge.last_seen < 200.0 for edge in edges)
        assert not any(edge.dst_entity == "C3" or edge.dst_entity == "C5" for edge in edges)
        assert (
            exp.causal_graph_context.tripartite_edge_history["R1_user_to_dst"]["historical"]
            is False
        )

    # U1 alert at t=200 sees pre-existing C1->C2 (t=100).
    assert any(
        edge.src_entity == "U1@DOM1" and edge.dst_entity == "C2" and edge.last_seen == 100.0
        for edge in exp_a.causal_graph_context.edges
    )
    # Alert at t=260 DOES see t=200 and t=250 because they precede 260 strictly.
    assert any(edge.last_seen == 250.0 for edge in exp_c.causal_graph_context.edges)


def test_relations_directions_windows_hops_truncation_and_no_tracker_mutation() -> None:
    """Verify R1/R2/R3 directions, windowing, hops 1 vs 2, truncation, & read-only tracker."""
    tracker = TemporalGraphTracker(compact_mode=False)
    _commit_events(
        tracker,
        [
            _ev(10, "U1@DOM1", "C1", "C2"),   # old R1/R2/R3 outside narrow window
            _ev(90, "U1@DOM1", "C1", "C3"),   # recent R1/R2/R3 on query entities
            _ev(95, "U9@DOM1", "C3", "C8"),   # 2-hop edge incident on C3, not U1/C1/C4
        ],
    )
    users_before = tracker.indexer.num_users
    hosts_before = tracker.indexer.num_hosts
    committed_before = tracker.last_committed_time
    staged_before = tracker.staged_event_count

    # Query unseen C_UNSEEN with seen U1/C1 -> 1-hop finds U1->C2, U1->C3, C1->C2, C1->C3.
    alert = _make_alert_dict(
        t=100, user="U1@DOM1", src="C1", dst="C_UNSEEN", event_id="ev_probe"
    )
    ev_1hop = CausalSubgraphExtractor.extract(tracker, alert, max_hops=1, max_edges=50)
    ev_2hop = CausalSubgraphExtractor.extract(tracker, alert, max_hops=2, max_edges=50)
    ev_win = CausalSubgraphExtractor.extract(
        tracker, alert, max_hops=1, history_window_seconds=20, max_edges=50
    )
    ev_trunc = CausalSubgraphExtractor.extract(tracker, alert, max_hops=2, max_edges=2)

    # Zero mutation of tracker state even with unseen C_UNSEEN and unseen alert entities.
    unseen_alert = _make_alert_dict(
        t=100, user="U_NEW@DOM1", src="C_NEW1", dst="C_NEW2", event_id="ev_cold"
    )
    ev_cold = CausalSubgraphExtractor.extract(tracker, unseen_alert, max_hops=2, max_edges=10)
    assert ev_cold.available is True
    assert ev_cold.total_candidate_edges == 0
    assert tracker.indexer.num_users == users_before
    assert tracker.indexer.num_hosts == hosts_before
    assert tracker.last_committed_time == committed_before
    assert tracker.staged_event_count == staged_before

    # Verify forward relation semantics and node types across all 3 canonical relations.
    seen_rels: set[str] = set()
    for edge in ev_2hop.edges:
        seen_rels.add(edge.relation)
        if edge.relation == "logon_to":
            assert (edge.src_type, edge.dst_type) == (NODE_USER, NODE_HOST)
            assert edge.rel_tuple[1] == "logon_to"
        elif edge.relation == "originates_at":
            assert (edge.src_type, edge.dst_type) == (NODE_USER, NODE_HOST)
            assert edge.rel_tuple[1] == "originates_at"
        elif edge.relation == "communicates_with":
            assert (edge.src_type, edge.dst_type) == (NODE_HOST, NODE_HOST)
            assert edge.rel_tuple[1] == "communicates_with"
    assert seen_rels == {"logon_to", "originates_at", "communicates_with"}

    # 2-hop discovers t=95 edges (U9->C8, C3->C8), whereas 1-hop stays strictly on U1/C1.
    assert any(e.hop_distance == 2 and e.dst_entity == "C8" for e in ev_2hop.edges)
    assert all(e.hop_distance == 1 for e in ev_1hop.edges)
    assert not any(e.dst_entity == "C8" for e in ev_1hop.edges)

    # History window [80, 100) excludes t=10 edges.
    assert all(e.last_seen >= 80.0 for e in ev_win.edges)
    assert not any(e.last_seen == 10.0 for e in ev_win.edges)

    # Truncation metadata accurate.
    assert ev_trunc.truncated is True
    assert len(ev_trunc.edges) == 2
    assert ev_trunc.total_candidate_edges > 2


def test_gat_attention_score_invariance_parity_status_and_graphsage_not_applicable(
    tmp_path: Path,
) -> None:
    """Verify GATv2 attention, score-invariance, separate parity status, and GraphSAGE opt-out."""
    gat_ckpt, std_path = _make_synthetic_checkpoint(tmp_path, arch="gat")
    sage_ckpt, _ = _make_synthetic_checkpoint(tmp_path, arch="graphsage")

    gat_pred = CheckpointPredictor.from_checkpoint(
        gat_ckpt, standardizer_path=std_path, strict_d4_standardizer=True
    )
    sage_pred = CheckpointPredictor.from_checkpoint(
        sage_ckpt, standardizer_path=std_path, strict_d4_standardizer=True
    )

    tracker = TemporalGraphTracker(compact_mode=True)
    _commit_events(
        tracker,
        [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(20, "U1@DOM1", "C1", "C3"),
            _ev(30, "U2@DOM1", "C2", "C4"),
        ],
    )
    # Score on exact tracker snapshot at t=50 so exact_sampling_context=True can match.
    probe_alert_res = TemporalInferenceEngine(gat_pred, batch_size=128, seed=17).run(
        [_ev(50, "U1@DOM1", "C1", "C4")],
        initial_graph_state=tracker,
    )
    real_alert = probe_alert_res.alerts_buffer.get_alerts()[0]
    from dataclasses import asdict

    alert_dict = asdict(real_alert)
    alert_dict["split"] = alert_dict["split"].value

    # 1. Default exact_sampling_context=False keeps recomputed_score_verified=False.
    att_default, ver_default = GATAttentionExtractor.extract(
        gat_pred, tracker, alert_dict, seed=17, exact_sampling_context=False
    )
    assert att_default.available is True
    assert att_default.status == "extracted"
    assert att_default.score_invariance_verified is True
    assert len(att_default.per_target_relation_edges) > 0
    assert (
        att_default.caveat is not None
        and "do not prove causality" in att_default.caveat.lower()
    )
    # Per-(target_role, relation) softmax sum <= 1.0 + tol (top-K truncation can be <1.0).
    for rel_map in att_default.per_target_relation_edges.values():
        for items in rel_map.values():
            assert sum(item.mean_alpha for item in items) <= 1.0 + 1e-4

    assert ver_default.recomputed_score_verified is False
    assert ver_default.recomputed_score_parity_status == "not_verified"

    # 2. Issue 1: Even with deprecated exact_sampling_context=True and a coincidentally
    # matching single-query score, original inference parity remains not_verified.
    assert ver_default.recomputed_subgraph_anomaly_score == pytest.approx(
        ver_default.original_anomaly_score, rel=1e-5, abs=1e-5
    )
    att_flag, ver_flag = GATAttentionExtractor.extract(
        gat_pred, tracker, alert_dict, seed=17, exact_sampling_context=True
    )
    assert att_flag.score_invariance_verified is True
    assert ver_flag.recomputed_score_verified is False
    assert ver_flag.recomputed_score_parity_status == "not_verified"
    assert "cannot be independently verified" in ver_flag.recomputed_score_parity_reason
    assert "ignored as parity proof" in ver_flag.recomputed_score_parity_reason

    # 3. Caller-supplied subgraph pathway cannot be used to establish original parity.
    with pytest.raises(TypeError):
        GATAttentionExtractor.extract(  # type: ignore[call-arg]
            gat_pred,
            tracker,
            alert_dict,
            seed=17,
            verified_original_subgraph=None,
        )

    # 4. GraphSAGE explicitly reports not_applicable_graphsage cleanly.
    att_sage, ver_sage = GATAttentionExtractor.extract(sage_pred, tracker, alert_dict, seed=17)
    assert att_sage.available is False
    assert att_sage.status == "not_applicable_graphsage"
    assert ver_sage.model_architecture == "graphsage"


def test_determinism_alerts_only_post_alert_compact_and_incomplete_val_provenance(
    tmp_path: Path,
) -> None:
    """Verify determinism, alerts-only mode, post-alert compact block, & incomplete val status."""
    gat_ckpt, std_path = _make_synthetic_checkpoint(tmp_path, arch="gat")
    gat_pred = CheckpointPredictor.from_checkpoint(
        gat_ckpt, standardizer_path=std_path, strict_d4_standardizer=True
    )

    pre_alert = _make_alert_dict(t=100, user="U1@DOM1", src="C1", dst="C2", event_id="ev_100")

    # 1. Alerts-only mode succeeds explicitly marking graph/attention unavailable.
    b1 = AlertExplainer().explain([pre_alert])
    b2 = AlertExplainer().explain([pre_alert])
    d1, d2 = b1.to_dict(), b2.to_dict()
    d1["generated_at"] = d2["generated_at"] = "FIXED"
    assert d1 == d2
    assert b1.explanations[0].causal_graph_context.available is False
    assert b1.explanations[0].causal_graph_context.status == "unavailable_no_graph_state"
    assert b1.replay_provenance.history_completeness_status == "unavailable_alerts_only"

    # 2. Post-alert compact tracker state without replay cannot isolate G_<t_alert.
    compact_tracker = TemporalGraphTracker(compact_mode=True)
    _commit_events(compact_tracker, [_ev(150, "U1@DOM1", "C1", "C2")])
    post_bundle = AlertExplainer(predictor=gat_pred, seed=17).explain(
        [pre_alert], initial_graph_state=compact_tracker
    )
    ctx_post = post_bundle.explanations[0].causal_graph_context
    assert ctx_post.available is False
    assert ctx_post.status == "unavailable_post_alert_compact_state"
    assert (
        post_bundle.explanations[0].attention_evidence.status
        == "unavailable_no_causal_graph_state"
    )
    assert (
        post_bundle.replay_provenance.history_completeness_status
        == "unavailable_post_alert_compact_state"
    )

    # 3. Validation binary replay without Train state marks incomplete prior history.
    raw_file = tmp_path / "val_synth.txt"
    raw_file.write_text(
        "\n".join(
            [
                _format_lanl_line(_ev(10, "U1@DOM1", "C1", "C2")),
                _format_lanl_line(_ev(691200, "U1@DOM1", "C1", "C3")),
                _format_lanl_line(_ev(691210, "U1@DOM1", "C1", "C4")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    build_d4_event_shards(raw_file, cache_dir, verify_source=False)
    val_it = BinaryEventBatchIterator(cache_dir, split="val", verify_checksum=True)
    val_alert = _make_alert_dict(t=691210, user="U1@DOM1", src="C1", dst="C4", event_id="ev_val")
    val_bundle = AlertExplainer().explain([val_alert], replay_source=val_it)
    assert (
        val_bundle.replay_provenance.history_completeness_status
        == "incomplete_missing_prior_partition_history"
    )
    assert val_bundle.replay_provenance.selected_partition == "validation"


def test_conservative_mitre_mapping_and_test_partition_protection(tmp_path: Path) -> None:
    """Verify conservative low-confidence MITRE candidates, unsupported list, & Test rejection."""
    # Cross-host Network LogOn -> T1078 + T1021 low-confidence candidates only.
    a_net = _make_alert_dict(
        t=200,
        user="U1@DOM1",
        src="C1",
        dst="C2",
        event_id="ev_net",
        logon_type="Network",
    )
    res_net = map_alert_to_mitre(a_net)
    d_net = res_net.to_dict()
    assert d_net["is_confirmed_attack_technique"] is False
    assert [c.technique_id for c in res_net.candidate_techniques] == ["T1078", "T1021"]
    for cand in res_net.candidate_techniques:
        assert cand.status == "candidate"
        assert cand.confidence == "low"
        assert cand.observed_evidence
        assert cand.limitations
    t1021 = res_net.candidate_techniques[1]
    assert any(
        "does not prove a specific remote-service protocol" in lim
        for lim in t1021.limitations
    )
    assert res_net.unsupported_techniques == UNSUPPORTED_TECHNIQUES
    assert any(u["technique_id"] == "T1059" for u in res_net.unsupported_techniques)

    # Unknown logon_type or LogOff -> excludes T1021 cleanly.
    a_unk = _make_alert_dict(
        t=200, user="U1@DOM1", src="C1", dst="C2", event_id="ev_unk", logon_type="?"
    )
    res_unk = map_alert_to_mitre(a_unk)
    assert [c.technique_id for c in res_unk.candidate_techniques] == ["T1078"]
    assert any(item["technique_id"] == "T1021" for item in res_unk.insufficient_telemetry)

    # Test-period exclusion [1036800, 1296000) enforced everywhere.
    test_alert = _make_alert_dict(
        t=TEST_START_TIME, user="U1@DOM1", src="C1", dst="C2", event_id="ev_test"
    )
    with pytest.raises(ValueError, match="Test partition"):
        AlertExplainer().explain([test_alert])

    # Event at TEST_END_TIME allowed as non-Test; replay crossing TEST_START_TIME rejected.
    raw_test_stream = [
        _ev(100, "U1@DOM1", "C1", "C2"),
        _ev(TEST_START_TIME + 5, "U1@DOM1", "C1", "C3"),
    ]
    post_alert = _make_alert_dict(
        t=TEST_END_TIME + 10, user="U1@DOM1", src="C1", dst="C9", event_id="ev_post"
    )
    with pytest.raises(ValueError, match="Test partition"):
        AlertExplainer().explain([post_alert], replay_source=raw_test_stream)

    # Export JSON and JSONL cleanly atomically.
    bundle = AlertExplainer().explain([a_net])
    out_json = tmp_path / "exp.json"
    out_jsonl = tmp_path / "exp.jsonl"
    bundle.export_json(out_json)
    bundle.export_jsonl(out_jsonl)
    assert json.loads(out_json.read_text(encoding="utf-8"))["explanation_count"] == 1
    jsonl_lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 1
    assert json.loads(jsonl_lines[0])["event"]["event_id"] == "ev_net"


def test_replay_history_completeness_continuity_and_gap_detection(tmp_path: Path) -> None:
    """Verify verified vs assumed vs incomplete coverage, truncation, gaps, & future leaks."""
    init_tracker = TemporalGraphTracker(compact_mode=True)
    _commit_events(
        init_tracker,
        [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(100, "U1@DOM1", "C2", "C3"),
        ],
    )
    alert_200 = _make_alert_dict(t=200, user="U1@DOM1", src="C2", dst="C4", event_id="ev_200")
    alert_600 = _make_alert_dict(t=600, user="U1@DOM1", src="C3", dst="C9", event_id="ev_600")

    # 1. Initial state at t=100, raw replay starting at t=500, alert at t=600 -> incomplete.
    gap_stream = [
        _ev(500, "U1@DOM1", "C3", "C4"),
        _ev(550, "U2@DOM1", "C4", "C5"),
        _ev(600, "U1@DOM1", "C3", "C9"),
        _ev(650, "U1@DOM1", "C9", "C10"),
    ]
    b_gap = AlertExplainer().explain(
        [alert_600], initial_graph_state=init_tracker, replay_source=gap_stream
    )
    ev_gap = b_gap.explanations[0]
    assert ev_gap.replay_provenance.initial_state_last_committed_time == 100.0
    assert ev_gap.replay_provenance.required_coverage_start == 101
    assert ev_gap.replay_provenance.effective_replay_coverage_start == 500
    assert ev_gap.replay_provenance.events_committed == 2
    assert ev_gap.replay_provenance.coverage_verification_state == "coverage_incomplete"
    assert ev_gap.replay_provenance.history_completeness_status == "incomplete_replay_coverage_gap"
    assert b_gap.replay_provenance.coverage_verification_state == "coverage_incomplete"
    assert b_gap.replay_provenance.history_completeness_status == "incomplete_replay_coverage_gap"
    assert ev_gap.causal_graph_context.status == "incomplete_replay_coverage_gap"
    assert all(e.last_seen < 600.0 for e in ev_gap.causal_graph_context.edges)

    # 2. Raw stream beginning cleanly at required start (t=101 after t=100 OR t=0 with no init)
    # lacks a trusted complete-source manifest -> coverage_assumed, NEVER complete_up_to_alert.
    cont_raw = [
        _ev(101, "U1@DOM1", "C2", "C4"),
        _ev(500, "U1@DOM1", "C4", "C5"),
        _ev(600, "U1@DOM1", "C3", "C9"),
        _ev(650, "U1@DOM1", "C9", "C10"),
    ]
    b_assumed = AlertExplainer().explain(
        [alert_600], initial_graph_state=init_tracker, replay_source=cont_raw
    )
    ev_as = b_assumed.explanations[0]
    assert ev_as.replay_provenance.initial_state_last_committed_time == 100.0
    assert ev_as.replay_provenance.required_coverage_start == 101
    assert ev_as.replay_provenance.effective_replay_coverage_start == 101
    assert ev_as.replay_provenance.coverage_verification_state == "coverage_assumed"
    assert (
        ev_as.replay_provenance.history_completeness_status
        == "assumed_complete_unverified_source"
    )
    assert b_assumed.replay_provenance.coverage_verification_state == "coverage_assumed"
    assert (
        b_assumed.replay_provenance.history_completeness_status
        == "assumed_complete_unverified_source"
    )
    assert all(e.last_seen < 600.0 for e in ev_as.causal_graph_context.edges)
    assert not any(e.dst_entity == "C10" for e in ev_as.causal_graph_context.edges)

    # Unanchored raw stream starting at t=0 is likewise coverage_assumed.
    zero_raw = [_ev(0, "U1@DOM1", "C1", "C2"), *cont_raw]
    b_zero_raw = AlertExplainer().explain([alert_600], replay_source=zero_raw)
    assert (
        b_zero_raw.explanations[0].replay_provenance.coverage_verification_state
        == "coverage_assumed"
    )
    assert (
        b_zero_raw.replay_provenance.history_completeness_status
        == "assumed_complete_unverified_source"
    )
    assert b_zero_raw.replay_provenance.coverage_verification_state == "coverage_assumed"
    assert (
        b_zero_raw.replay_provenance.history_completeness_status
        == "assumed_complete_unverified_source"
    )

    # 3. Unanchored raw replay beginning after t=0 -> coverage_incomplete.
    b_no_init_gap = AlertExplainer().explain([alert_600], replay_source=cont_raw)
    assert (
        b_no_init_gap.explanations[0].replay_provenance.coverage_verification_state
        == "coverage_incomplete"
    )
    assert (
        b_no_init_gap.explanations[0].replay_provenance.history_completeness_status
        == "incomplete_unverified_prefix_gap"
    )
    assert b_no_init_gap.replay_provenance.coverage_verification_state == "coverage_incomplete"

    # 4. Verified full-prefix train binary manifest -> coverage_verified & complete_up_to_alert.
    raw_cache_src = tmp_path / "full_prefix.txt"
    raw_cache_src.write_text(
        "\n".join(
            [
                _format_lanl_line(_ev(10, "U1@DOM1", "C1", "C2")),
                _format_lanl_line(_ev(500, "U1@DOM1", "C2", "C3")),
                _format_lanl_line(_ev(600, "U1@DOM1", "C3", "C9")),
                _format_lanl_line(_ev(650, "U1@DOM1", "C9", "C10")),
                _format_lanl_line(_ev(691210, "U1@DOM1", "C1", "C4")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "prefix_cache"
    build_d4_event_shards(raw_cache_src, cache_dir, verify_source=False)
    train_it = BinaryEventBatchIterator(cache_dir, split="train", verify_checksum=True)
    b_train_bin = AlertExplainer().explain([alert_600], replay_source=train_it)
    ev_tb = b_train_bin.explanations[0]
    assert ev_tb.replay_provenance.required_coverage_start == 0
    assert ev_tb.replay_provenance.effective_replay_coverage_start == 0
    assert ev_tb.replay_provenance.coverage_verification_state == "coverage_verified"
    assert ev_tb.replay_provenance.history_completeness_status == "complete_up_to_alert_boundary"
    assert b_train_bin.replay_provenance.coverage_verification_state == "coverage_verified"
    assert (
        b_train_bin.replay_provenance.history_completeness_status
        == "complete_up_to_alert_boundary"
    )
    assert all(e.last_seen < 600.0 for e in ev_tb.causal_graph_context.edges)

    # 5. Truncated replay (replay_max_time < alert_time) -> coverage_incomplete on event & bundle.
    b_trunc = AlertExplainer().explain(
        [alert_200, alert_600],
        replay_source=train_it,
        replay_max_time=300,
    )
    # Alert at t=200 precedes truncation limit 300; alert at t=600 exceeds 300 -> bundle incomplete.
    assert (
        b_trunc.explanations[0].replay_provenance.coverage_verification_state
        == "coverage_verified"
    )
    assert (
        b_trunc.explanations[1].replay_provenance.coverage_verification_state
        == "coverage_incomplete"
    )
    assert (
        b_trunc.explanations[1].replay_provenance.history_completeness_status
        == "incomplete_partial_history_window"
    )
    assert b_trunc.replay_provenance.coverage_verification_state == "coverage_incomplete"
    assert (
        b_trunc.replay_provenance.history_completeness_status
        == "mixed_incomplete_or_assumed_history"
    )

    # Mixed bundle with coverage_assumed + coverage_incomplete never reports complete.
    b_mixed = AlertExplainer().explain(
        [alert_200, alert_600],
        replay_source=zero_raw,
        replay_max_time=300,
    )
    assert (
        b_mixed.explanations[0].replay_provenance.coverage_verification_state
        == "coverage_assumed"
    )
    assert (
        b_mixed.explanations[1].replay_provenance.coverage_verification_state
        == "coverage_incomplete"
    )
    assert b_mixed.replay_provenance.coverage_verification_state == "coverage_incomplete"
    assert (
        b_mixed.replay_provenance.history_completeness_status
        == "mixed_incomplete_or_assumed_history"
    )

