"""Synthetic tests for Phase 7.4 Milestone 1 GraphSentinel analyst dashboard."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from graphsentinel.dashboard import (
    AlertFilterQuery,
    ChainFilterQuery,
    DashboardIntegrityError,
    DashboardMissingError,
    DashboardServer,
    DashboardTestBoundaryError,
    DashboardUsageError,
    build_daily_distribution_svg,
    load_dashboard_store,
    parse_chain_filter_query,
)
from graphsentinel.explainability.explainer import EXPLANATION_SCHEMA_VERSION
from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME, time_to_day
from graphsentinel.utils.provenance import compute_file_sha256


def _make_alert_record(
    *,
    event_id: str,
    time_sec: int,
    rank: int,
    anomaly_score: float,
    src_user: str = "U1@DOM1",
    src_computer: str = "C1",
    dst_computer: str = "C2",
    model_architecture: str = "gat",
    model_name: str = "HeteroGAT",
    cold_user: bool = False,
    cold_src: bool = False,
    cold_dst: bool = False,
    stream_seq: int = 0,
    in_budgets: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "time": time_sec,
        "day_index": time_to_day(time_sec),
        "split": "val" if time_sec >= 691200 else "train",
        "src_user": src_user,
        "dst_user": src_user,
        "src_computer": src_computer,
        "dst_computer": dst_computer,
        "auth_type": "Kerberos",
        "logon_type": "Network",
        "orientation": "LogOn",
        "result": "Success",
        "modality_mask": [1, 1, 1],
        "event_id": event_id,
        "stream_seq": stream_seq,
        "line_no": stream_seq + 1,
        "model_name": model_name,
        "model_architecture": model_architecture,
        "checkpoint_path": "local/checkpoints/ckpt.pt",
        "checkpoint_sha256": "a" * 64,
        "checkpoint_schema_version": "1.4",
        "checkpoint_epoch": 2,
        "compatibility_score": -anomaly_score,
        "anomaly_score": anomaly_score,
        "score_direction": "higher_is_more_anomalous",
        "is_cold_start_user": cold_user,
        "is_cold_start_src_host": cold_src,
        "is_cold_start_dst_host": cold_dst,
        "rank": rank,
        "in_budgets": (
            in_budgets
            if in_budgets is not None
            else [k for k in (50, 100, 500, 1000) if rank <= k]
        ),
    }


def _write_alerts_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )
    return path


def _make_explanation_record(
    alert_rec: dict[str, Any],
    *,
    coverage_state: str = "coverage_verified",
    completeness_status: str = "complete_up_to_alert_boundary",
    edge_first_seen: int = 10,
    edge_last_seen: int = 20,
    attack_chain_id: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "event": {
            "event_id": alert_rec["event_id"],
            "time": alert_rec["time"],
            "day_index": alert_rec["day_index"],
            "split": alert_rec["split"],
            "src_user": alert_rec["src_user"],
            "dst_user": alert_rec["dst_user"],
            "src_computer": alert_rec["src_computer"],
            "dst_computer": alert_rec["dst_computer"],
            "auth_type": alert_rec["auth_type"],
            "logon_type": alert_rec["logon_type"],
            "orientation": alert_rec["orientation"],
            "result": alert_rec["result"],
            "modality_mask": alert_rec["modality_mask"],
            "rank": alert_rec["rank"],
            "in_budgets": alert_rec["in_budgets"],
            "stream_seq": alert_rec["stream_seq"],
            "line_no": alert_rec["line_no"],
            "cold_start_flags": {
                "is_cold_start_user": alert_rec["is_cold_start_user"],
                "is_cold_start_src_host": alert_rec["is_cold_start_src_host"],
                "is_cold_start_dst_host": alert_rec["is_cold_start_dst_host"],
            },
        },
        "model_prediction": {
            "model_architecture": alert_rec["model_architecture"],
            "model_name": alert_rec["model_name"],
            "checkpoint_path": alert_rec["checkpoint_path"],
            "checkpoint_sha256": alert_rec["checkpoint_sha256"],
            "checkpoint_schema_version": alert_rec["checkpoint_schema_version"],
            "checkpoint_epoch": alert_rec["checkpoint_epoch"],
            "compatibility_score": alert_rec["compatibility_score"],
            "anomaly_score": alert_rec["anomaly_score"],
            "score_direction": alert_rec["score_direction"],
            "recomputed_subgraph_compatibility_score": alert_rec["compatibility_score"],
            "recomputed_subgraph_anomaly_score": alert_rec["anomaly_score"],
            "recomputed_score_verified": False,
            "recomputed_score_parity_status": "not_verified",
            "recomputed_score_parity_reason": "Phase 7.1 omits sampling context",
        },
        "causal_graph_context": {
            "available": True,
            "status": "reconstructed_strict_pre_alert",
            "reconstruction_mode": "replay",
            "as_of_strict_upper_bound": alert_rec["time"],
            "tracker_last_committed_time": max(0, alert_rec["time"] - 1),
            "subgraph": {
                "max_hops": 2,
                "history_window_seconds": 3600,
                "max_edges": 50,
                "truncated": False,
                "total_candidate_edges": 1,
                "edges": [
                    {
                        "relation": "logon_to",
                        "rel_tuple": ["user", "logon_to", "host"],
                        "src_type": "user",
                        "src_entity": alert_rec["src_user"],
                        "dst_type": "host",
                        "dst_entity": alert_rec["dst_computer"],
                        "hop_distance": 1,
                        "traversed_relation": "logon_to",
                        "recurrence_count": 2,
                        "first_seen": edge_first_seen,
                        "last_seen": edge_last_seen,
                        "age_seconds": float(max(0, alert_rec["time"] - edge_last_seen)),
                    }
                ],
            },
        },
        "attention_evidence": {
            "available": False,
            "status": "not_extracted",
            "model_architecture": alert_rec["model_architecture"],
            "is_causal_proof": False,
        },
        "mitre_attack_candidates": {
            "is_confirmed_attack_technique": False,
            "candidate_techniques": [],
            "insufficient_telemetry": [],
            "unsupported_techniques": [],
        },
        "replay_provenance": {
            "replay_mode": "prefix_stream",
            "source_path": "synthetic.bin",
            "selected_partition": "val",
            "replay_start_time": 0,
            "replay_end_time": alert_rec["time"],
            "last_committed_timestamp": max(0, alert_rec["time"] - 1),
            "events_committed": 10,
            "history_completeness_status": completeness_status,
            "coverage_verification_state": coverage_state,
            "initial_state_last_committed_time": None,
            "required_coverage_start": 0,
            "effective_replay_coverage_start": 0,
            "notes": [],
        },
        "attack_chain_id": attack_chain_id,
    }


def _make_sample_alerts() -> list[dict[str, Any]]:
    return [
        _make_alert_record(
            event_id="ev-d0-1",
            time_sec=100,
            rank=1,
            anomaly_score=3.5,
            src_user="ALICE@CORP",
            src_computer="WKSTN01",
            dst_computer="SRV01",
            cold_user=True,
            stream_seq=0,
        ),
        _make_alert_record(
            event_id="ev-d0-2",
            time_sec=200,
            rank=2,
            anomaly_score=1.2,
            src_user="BOB@CORP",
            src_computer="WKSTN02",
            dst_computer="SRV02",
            stream_seq=1,
        ),
        _make_alert_record(
            event_id="ev-d1-1",
            time_sec=86500,
            rank=1,
            anomaly_score=4.8,
            src_user="CAROL@CORP",
            src_computer="WKSTN03",
            dst_computer="DC01",
            cold_dst=True,
            stream_seq=2,
        ),
        _make_alert_record(
            event_id="ev-d1-2",
            time_sec=86600,
            rank=2,
            anomaly_score=2.4,
            src_user="ALICE@CORP",
            src_computer="WKSTN01",
            dst_computer="DC01",
            stream_seq=3,
        ),
        _make_alert_record(
            event_id="ev-d1-3",
            time_sec=86700,
            rank=3,
            anomaly_score=0.5,
            src_user="DAVE@CORP",
            src_computer="WKSTN04",
            dst_computer="SRV03",
            stream_seq=4,
            in_budgets=[500, 1000],
        ),
    ]


@contextmanager
def _running_server(
    store: Any, *, default_page_size: int = 25
) -> Generator[DashboardServer, None, None]:
    srv = DashboardServer(store, host="127.0.0.1", port=0, default_page_size=default_page_size)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        thread.join(timeout=3.0)
        srv.server_close()


def _http_request(url: str, *, method: str = "GET") -> tuple[int, Any, bytes]:
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), err.headers, err.read()


class TestPhase74Milestone1Dashboard:
    def test_empty_standby_state_renders_cleanly_over_localhost(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty_run"
        empty_dir.mkdir()
        store = load_dashboard_store(run_dir=empty_dir)
        assert store.is_empty is True
        assert store.provenance.mode == "empty_state"
        assert store.provenance.coverage_badge == "empty"

        with _running_server(store) as srv:
            status_root, headers_root, body_root = _http_request(f"{srv.url}/")
            assert status_root == 200
            html_root = body_root.decode("utf-8")
            assert "Standby State" in html_root
            assert "No daily alert distribution available" in html_root
            assert "READ-ONLY" in html_root
            assert headers_root["X-Content-Type-Options"] == "nosniff"
            assert headers_root["X-Frame-Options"] == "DENY"
            assert "script-src 'none'" in headers_root["Content-Security-Policy"]

            status_alerts, _, body_alerts = _http_request(f"{srv.url}/alerts")
            assert status_alerts == 200
            assert "No Alert Artifacts Loaded" in body_alerts.decode("utf-8")

            status_health, _, body_health = _http_request(f"{srv.url}/healthz")
            assert status_health == 200
            health = json.loads(body_health.decode("utf-8"))
            assert health["read_only"] is True
            assert health["labels_used"] is False
            assert health["test_partition_protected"] is True
            assert health["is_empty"] is True

    def test_overview_alerts_pagination_filtering_and_svg(self, tmp_path: Path) -> None:
        alerts = _make_sample_alerts()
        alerts_path = _write_alerts_jsonl(tmp_path / "alerts_top1000.jsonl", alerts)
        metrics_path = tmp_path / "inference_metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "phase": "7.1",
                    "finished_at_utc": "2026-12-25T10:00:00Z",
                    "labels_used": False,
                    "test_partition_protected": True,
                    "budgets_per_day": [50, 100, 500, 1000],
                    "output_k": 1000,
                    "metrics": {
                        "scored_events": 100,
                        "retained_alerts": 5,
                        "throughput_events_per_sec": 250.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        before_alerts_sha = compute_file_sha256(alerts_path)
        before_metrics_sha = compute_file_sha256(metrics_path)

        store = load_dashboard_store(run_dir=tmp_path)
        assert store.is_empty is False
        assert store.provenance.mode == "alerts_only"
        assert store.provenance.coverage_badge == "alerts_only"
        assert len(store.alerts) == 5

        svg_a = build_daily_distribution_svg(store.daily_summaries)
        svg_b = build_daily_distribution_svg(store.daily_summaries)
        assert svg_a == svg_b
        assert 'href="/alerts?day=0"' in svg_a
        assert 'href="/alerts?day=1"' in svg_a
        assert "D0" in svg_a and "D1" in svg_a

        with _running_server(store, default_page_size=2) as srv:
            st, _, body = _http_request(f"{srv.url}/")
            assert st == 200
            overview_html = body.decode("utf-8")
            assert "Daily Alert Distribution (SVG)" in overview_html
            assert before_alerts_sha in overview_html
            assert "CAROL@CORP" in overview_html

            # Page 1 and Page 2 pagination (page_size=2 -> 3 pages total)
            st1, _, b1 = _http_request(f"{srv.url}/alerts?page=1&page_size=2")
            st2, _, b2 = _http_request(f"{srv.url}/alerts?page=2&page_size=2")
            assert st1 == 200 and st2 == 200
            p1_html = b1.decode("utf-8")
            p2_html = b2.decode("utf-8")
            assert "Showing 1–2 of 5" in p1_html
            assert "ev-d0-1" in p1_html
            assert "ev-d1-1" not in p1_html
            assert "Showing 3–4 of 5" in p2_html
            assert "ev-d1-1" in p2_html

            # Filtering by entity search + cold_start + k budget + day
            st_f, _, bf = _http_request(f"{srv.url}/alerts?search=ALICE&day=1")
            assert st_f == 200
            f_html = bf.decode("utf-8")
            assert "Showing 1–1 of 1" in f_html
            assert "ev-d1-2" in f_html
            assert "ev-d0-1" not in f_html

            st_c, _, bc = _http_request(f"{srv.url}/alerts?cold_start=yes")
            assert st_c == 200
            c_html = bc.decode("utf-8")
            assert "Showing 1–2 of 2" in c_html
            assert "ev-d0-1" in c_html
            assert "ev-d1-1" in c_html
            assert "ev-d0-2" not in c_html

            st_k, _, bk = _http_request(f"{srv.url}/alerts?k=50&min_score=3.0")
            assert st_k == 200
            k_html = bk.decode("utf-8")
            assert "Showing 1–2 of 2" in k_html
            assert "ev-d1-3" not in k_html

        assert compute_file_sha256(alerts_path) == before_alerts_sha
        assert compute_file_sha256(metrics_path) == before_metrics_sha

    def test_html_and_svg_xss_escaping_plus_read_only_methods_and_404(self, tmp_path: Path) -> None:
        xss_user = '<script>alert("xss")</script>'
        xss_host = 'C1" onclick="alert(2)'
        rec = _make_alert_record(
            event_id="ev-xss-1",
            time_sec=120,
            rank=1,
            anomaly_score=5.0,
            src_user=xss_user,
            src_computer=xss_host,
            dst_computer="SRV<9>",
            model_name="Model<img>",
        )
        alerts_path = _write_alerts_jsonl(tmp_path / "alerts_top1000.jsonl", [rec])
        store = load_dashboard_store(alerts_jsonl=alerts_path)

        with _running_server(store) as srv:
            for route in ("/", "/alerts"):
                st, _, body = _http_request(f"{srv.url}{route}")
                assert st == 200
                text = body.decode("utf-8")
                assert xss_user not in text
                assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in text
                assert 'onclick="alert(2)"' not in text

            # Mutating HTTP verbs rejected with 405
            for verb in ("POST", "PUT", "PATCH", "DELETE"):
                st_m, hdrs_m, body_m = _http_request(f"{srv.url}/alerts", method=verb)
                assert st_m == 405
                assert hdrs_m["Allow"] == "GET, HEAD"
                assert "Method Not Allowed" in body_m.decode("utf-8")

            # HEAD supported read-only
            st_h, _, body_h = _http_request(f"{srv.url}/", method="HEAD")
            assert st_h == 200
            assert body_h == b""

            # Unknown path returns 404 safely without filesystem probing
            st_404, _, body_404 = _http_request(f"{srv.url}/../../etc/passwd")
            assert st_404 == 404
            assert "Not Found" in body_404.decode("utf-8")

    @pytest.mark.parametrize(
        "cov_state,expected_banner",
        [
            ("coverage_verified", "COVERAGE: VERIFIED"),
            ("coverage_assumed", "COVERAGE: ASSUMED"),
            ("coverage_incomplete", "COVERAGE: INCOMPLETE"),
        ],
    )
    def test_explanations_json_coverage_badges(
        self, tmp_path: Path, cov_state: str, expected_banner: str
    ) -> None:
        rec = _make_alert_record(event_id="ev-cov-1", time_sec=500, rank=1, anomaly_score=2.5)
        exp = _make_explanation_record(
            rec,
            coverage_state=cov_state,
            completeness_status="complete_up_to_alert_boundary"
            if cov_state == "coverage_verified"
            else "incomplete_history",
        )
        bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "generated_at": "2026-12-25T10:00:00Z",
            "alerts_jsonl": None,
            "checkpoint_provenance": None,
            "initial_state_provenance": {"provided": False},
            "replay_provenance": exp["replay_provenance"],
            "explanation_count": 1,
            "attack_chain_count": 0,
            "explanations": [exp],
            "attack_chains": [],
        }
        exp_path = tmp_path / "explanations.json"
        exp_path.write_text(json.dumps(bundle), encoding="utf-8")
        store = load_dashboard_store(explanations_json=exp_path)
        assert store.provenance.coverage_badge == cov_state
        with _running_server(store) as srv:
            st, _, body = _http_request(f"{srv.url}/")
            assert st == 200
            assert expected_banner in body.decode("utf-8")

    def test_nonlocal_bind_blocked_by_default(self, tmp_path: Path) -> None:
        store = load_dashboard_store()
        with pytest.raises(DashboardUsageError, match="non-loopback"):
            DashboardServer(store, host="0.0.0.0", port=0, allow_nonlocal_bind=False)

    def test_test_period_and_integrity_rejections(self, tmp_path: Path) -> None:
        # 1. Alerts JSONL inside Test interval rejected
        bad_alerts = _write_alerts_jsonl(
            tmp_path / "bad_test_alerts.jsonl",
            [
                _make_alert_record(
                    event_id="ev-test", time_sec=TEST_START_TIME, rank=1, anomaly_score=1.0
                )
            ],
        )
        with pytest.raises(DashboardTestBoundaryError):
            load_dashboard_store(alerts_jsonl=bad_alerts)

        # 2. Boundary record at TEST_END_TIME allowed by Test interval check
        post_alerts = _write_alerts_jsonl(
            tmp_path / "post_end_alerts.jsonl",
            [
                _make_alert_record(
                    event_id="ev-post", time_sec=TEST_END_TIME, rank=1, anomaly_score=1.0
                )
            ],
        )
        store_post = load_dashboard_store(alerts_jsonl=post_alerts)
        assert len(store_post.alerts) == 1

        # 3. Explanations JSON containing Test-period subgraph edge timestamp rejected
        ok_rec = _make_alert_record(event_id="ev-ok", time_sec=500, rank=1, anomaly_score=1.5)
        bad_exp = _make_explanation_record(ok_rec, edge_last_seen=TEST_START_TIME + 5)
        bad_bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "explanations": [bad_exp],
            "attack_chains": [],
        }
        bad_exp_path = tmp_path / "bad_exp.json"
        bad_exp_path.write_text(json.dumps(bad_bundle), encoding="utf-8")
        with pytest.raises(DashboardTestBoundaryError):
            load_dashboard_store(explanations_json=bad_exp_path)

        # 4. Explanations JSONL with Test event timestamp rejected
        bad_exp_ev = _make_explanation_record(
            _make_alert_record(
                event_id="ev-jsonl-test",
                time_sec=TEST_START_TIME + 100,
                rank=1,
                anomaly_score=1.0,
            )
        )
        bad_jsonl_path = tmp_path / "bad_exp.jsonl"
        bad_jsonl_path.write_text(json.dumps(bad_exp_ev) + "\n", encoding="utf-8")
        with pytest.raises(DashboardTestBoundaryError):
            load_dashboard_store(explanations_jsonl=bad_jsonl_path)

        # 5. Tampered confirmed MITRE claim rejected
        tampered_exp = _make_explanation_record(ok_rec)
        tampered_exp["mitre_attack_candidates"]["is_confirmed_attack_technique"] = True
        tampered_path = tmp_path / "tampered.json"
        tampered_path.write_text(
            json.dumps(
                {
                    "schema_version": EXPLANATION_SCHEMA_VERSION,
                    "explanations": [tampered_exp],
                    "attack_chains": [],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(DashboardIntegrityError):
            load_dashboard_store(explanations_json=tampered_path)

        # 6. Missing explicit file fails closed
        with pytest.raises(DashboardMissingError):
            load_dashboard_store(alerts_jsonl=tmp_path / "does_not_exist.jsonl")


def _make_rich_m2_bundle(
    *,
    with_chains: bool = True,
    with_mitre: bool = True,
    arch: str = "gat",
) -> dict[str, Any]:
    r1 = _make_alert_record(
        event_id="ev-chain-1",
        time_sec=400,
        rank=1,
        anomaly_score=4.2,
        src_user="U_SEC@CORP",
        src_computer="WK01",
        dst_computer="SRV01",
        model_architecture=arch,
        stream_seq=10,
    )
    r2 = _make_alert_record(
        event_id="ev-chain-2",
        time_sec=700,
        rank=2,
        anomaly_score=3.9,
        src_user="U_SEC@CORP",
        src_computer="SRV01",
        dst_computer="DC01",
        model_architecture=arch,
        stream_seq=11,
    )
    exp1 = _make_explanation_record(
        r1,
        edge_first_seen=50,
        edge_last_seen=350,
        attack_chain_id="chain_0001" if with_chains else None,
    )
    exp1["causal_graph_context"]["tripartite_edge_history"] = {
        "R1_user_to_dst": {
            "historical": True,
            "count": 2,
            "first_seen": 50.0,
            "last_seen": 350.0,
            "log_interval": 1.0,
        },
        "R2_user_to_src": {
            "historical": False,
            "count": 0,
            "first_seen": -1.0,
            "last_seen": -1.0,
            "log_interval": 0.0,
        },
        "R3_src_to_dst": {
            "historical": True,
            "count": 1,
            "first_seen": 100.0,
            "last_seen": 100.0,
            "log_interval": 0.0,
        },
    }
    if arch == "gat":
        exp1["attention_evidence"] = {
            "available": True,
            "status": "extracted_gatv2",
            "model_architecture": "gat",
            "is_causal_proof": False,
            "attribution_signal": "gatv2_layer_attention",
            "layer_idx": 1,
            "sampled_fanout": [15, 10],
            "score_invariance_verified": True,
            "caveat": (
                "Attention weights are per-relation softmax coefficients and "
                "do not prove causality."
            ),
            "per_target_relation_edges": {
                "dst_host": {
                    "R1_logon_to": [
                        {
                            "target_role": "dst_host",
                            "target_entity": "SRV01",
                            "relation": "R1_logon_to",
                            "source_type": "user",
                            "source_entity": "U_SEC@CORP",
                            "mean_alpha": 0.75,
                            "head_alphas": [0.7, 0.8],
                            "edge_count": 2,
                            "edge_last_seen": 350.0,
                        }
                    ]
                }
            },
        }
    else:
        exp1["attention_evidence"] = {
            "available": False,
            "status": "not_applicable_graphsage",
            "model_architecture": "graphsage",
            "is_causal_proof": False,
            "reason": "HeteroGraphSAGE does not compute attention weights.",
        }

    if with_mitre:
        exp1["mitre_attack_candidates"] = {
            "is_confirmed_attack_technique": False,
            "candidate_techniques": [
                {
                    "technique_id": "T1078",
                    "name": "Valid Accounts",
                    "tactic": "TA0001 / TA0008",
                    "status": "candidate",
                    "confidence": "low",
                    "observed_evidence": ["Event t=400: orientation=LogOn, result=Success"],
                    "rationale": "Successful anomalous logon could reflect valid or abused creds.",
                    "limitations": ["Cannot verify intent from auth telemetry alone."],
                }
            ],
            "insufficient_telemetry": [
                {
                    "technique_id": "T1021",
                    "name": "Remote Services",
                    "reason": "Synthetic test omission for T1021.",
                }
            ],
            "unsupported_techniques": [],
        }

    exp2 = _make_explanation_record(
        r2,
        edge_first_seen=80,
        edge_last_seen=600,
        attack_chain_id="chain_0001" if with_chains else None,
    )
    chains = (
        [
            {
                "chain_id": "chain_0001",
                "confirmation_status": "correlative_candidate_only",
                "is_confirmed_lateral_movement": False,
                "start_time": 400,
                "end_time": 700,
                "duration_seconds": 300,
                "event_count": 2,
                "event_ids": ["ev-chain-1", "ev-chain-2"],
                "events": [
                    {
                        "event_id": "ev-chain-1",
                        "time": 400,
                        "day_index": 0,
                        "src_user": "U_SEC@CORP",
                        "src_computer": "WK01",
                        "dst_computer": "SRV01",
                        "anomaly_score": 4.2,
                        "rank": 1,
                        "r1_relationship_status": "repeated_r1",
                    },
                    {
                        "event_id": "ev-chain-2",
                        "time": 700,
                        "day_index": 0,
                        "src_user": "U_SEC@CORP",
                        "src_computer": "SRV01",
                        "dst_computer": "DC01",
                        "anomaly_score": 3.9,
                        "rank": 2,
                        "r1_relationship_status": "first_seen_r1",
                    },
                ],
                "links": [
                    {
                        "from_event_id": "ev-chain-1",
                        "to_event_id": "ev-chain-2",
                        "from_time": 400,
                        "to_time": 700,
                        "delta_t_seconds": 300,
                        "link_types": ["shared_user", "host_pivot_candidate"],
                        "shared_entities": {
                            "users": ["U_SEC@CORP"],
                            "pivot_hosts": ["SRV01"],
                        },
                    }
                ],
                "unique_users": ["U_SEC@CORP"],
                "unique_hosts": ["DC01", "SRV01", "WK01"],
                "min_anomaly_score": 3.9,
                "max_anomaly_score": 4.2,
                "relationship_novelty_summary": {
                    "first_seen_r1": 1,
                    "repeated_r1": 1,
                    "unknown_without_state": 0,
                },
            }
        ]
        if with_chains
        else []
    )
    return {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "generated_at": "2026-12-26T10:00:00Z",
        "alerts_jsonl": "local/synthetic/alerts_top1000.jsonl",
        "checkpoint_provenance": {"checkpoint_epoch": 2, "model_architecture": arch},
        "initial_state_provenance": {
            "provided": True,
            "source_path": "local/synthetic/init_tracker.pt",
            "sha256": "c" * 64,
            "schema_version": "1.0",
            "last_committed_time": 49.0,
            "compact_mode": False,
        },
        "replay_provenance": exp1["replay_provenance"],
        "explanation_count": 2,
        "attack_chain_count": len(chains),
        "explanations": [exp1, exp2],
        "attack_chains": chains,
    }


class TestPhase74Milestone2Dashboard:
    def test_milestone2_views_routes_and_provenance_honesty(self, tmp_path: Path) -> None:
        from graphsentinel.dashboard import build_attack_chain_svg, build_causal_subgraph_svg

        bundle = _make_rich_m2_bundle(with_chains=True, with_mitre=True, arch="gat")
        exp_path = tmp_path / "explanations.json"
        exp_path.write_text(json.dumps(bundle), encoding="utf-8")
        store = load_dashboard_store(explanations_json=exp_path)

        detail_lookup = store.lookup_alert("ev-chain-1", stream_seq=10)
        assert detail_lookup.found and not detail_lookup.ambiguous
        assert detail_lookup.detail is not None
        assert detail_lookup.detail.causal_status == "available"
        assert detail_lookup.detail.attention_status == "available"
        assert detail_lookup.detail.mitre_status == "available"

        c_svg_a = build_causal_subgraph_svg(
            bundle["explanations"][0]["causal_graph_context"], bundle["explanations"][0]["event"]
        )
        c_svg_b = build_causal_subgraph_svg(
            bundle["explanations"][0]["causal_graph_context"], bundle["explanations"][0]["event"]
        )
        assert c_svg_a == c_svg_b
        assert "STRICT PRE-ALERT BOUNDARY: t &lt; 400s" in c_svg_a

        ch_detail = store.get_chain_detail("chain_0001")
        assert ch_detail is not None
        assert ch_detail.events[0].resolved_stream_seq == 10
        assert ch_detail.events[0].is_ambiguous_id is False
        assert build_attack_chain_svg(ch_detail) == build_attack_chain_svg(ch_detail)

        with _running_server(store) as srv:
            # 1. Alert detail route
            st_d, _, body_d = _http_request(
                f"{srv.url}/alerts/detail?event_id=ev-chain-1&stream_seq=10"
            )
            assert st_d == 200
            html_d = body_d.decode("utf-8")
            assert "Observed Telemetry Facts" in html_d
            assert "Inferred Model Signals" in html_d
            assert "not_verified" in html_d
            assert (
                "score_invariance" in html_d
                or 'Score Invariance Verified: <span class="mono">True' in html_d
            )
            assert "is_causal_proof=False" in html_d
            assert "T1078" in html_d
            assert "chain_0001" in html_d

            # 2. Chains list & detail routes
            st_c, _, body_c = _http_request(f"{srv.url}/chains")
            assert st_c == 200
            html_c = body_c.decode("utf-8")
            assert "correlative_candidate_only" in html_c
            assert "is_confirmed_lateral_movement = false" in html_c

            st_cd, _, body_cd = _http_request(f"{srv.url}/chains/chain_0001")
            assert st_cd == 200
            html_cd = body_cd.decode("utf-8")
            assert "Confirmed Lateral Movement: False" in html_cd
            assert "host_pivot_candidate" in html_cd
            assert "/alerts/detail?event_id=ev-chain-1&amp;stream_seq=10" in html_cd

            # 3. MITRE page
            st_m, _, body_m = _http_request(f"{srv.url}/mitre")
            assert st_m == 200
            html_m = body_m.decode("utf-8")
            assert "T1078" in html_m
            assert "status=candidate · confidence=low" in html_m
            assert "T1059" in html_m and "T1003" in html_m

            # 4. Provenance page
            st_p, _, body_p = _http_request(f"{srv.url}/provenance")
            assert st_p == 200
            html_p = body_p.decode("utf-8")
            assert "integrity fingerprints only" in html_p
            assert "Reconstructed-Subgraph Score Invariance Verified" in html_p
            assert "not_verified" in html_p
            assert "c" * 64 in html_p

            # 5. Missing IDs & bad stream_seq fail cleanly
            st_nf, _, _ = _http_request(f"{srv.url}/chains/missing_chain")
            assert st_nf == 404
            st_badseq, _, _ = _http_request(
                f"{srv.url}/alerts/detail?event_id=ev-chain-1&stream_seq=abc"
            )
            assert st_badseq == 400

    def test_causal_timestamp_validation_amendment1(self, tmp_path: Path) -> None:
        base_bundle = _make_rich_m2_bundle(with_chains=True)

        # Case A: tripartite last_seen == event.time (scored event leaked into history)
        b1 = json.loads(json.dumps(base_bundle))
        b1["explanations"][0]["causal_graph_context"]["tripartite_edge_history"]["R1_user_to_dst"][
            "last_seen"
        ] = 400.0
        p1 = tmp_path / "leak_tripartite.json"
        p1.write_text(json.dumps(b1), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="Causal violation"):
            load_dashboard_store(explanations_json=p1)

        # Case B: first_seen > last_seen in subgraph edge
        b2 = json.loads(json.dumps(base_bundle))
        b2["explanations"][0]["causal_graph_context"]["subgraph"]["edges"][0]["first_seen"] = 390.0
        b2["explanations"][0]["causal_graph_context"]["subgraph"]["edges"][0]["last_seen"] = 100.0
        p2 = tmp_path / "inverted_interval.json"
        p2.write_text(json.dumps(b2), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="first_seen"):
            load_dashboard_store(explanations_json=p2)

        # Case C: attention_evidence edge_last_seen >= event.time
        b3 = json.loads(json.dumps(base_bundle))
        b3["explanations"][0]["attention_evidence"]["per_target_relation_edges"]["dst_host"][
            "R1_logon_to"
        ][0]["edge_last_seen"] = 405.0
        p3 = tmp_path / "leak_attention.json"
        p3.write_text(json.dumps(b3), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="edge_last_seen"):
            load_dashboard_store(explanations_json=p3)

        # Case D: is_causal_proof=True rejected
        b4 = json.loads(json.dumps(base_bundle))
        b4["explanations"][0]["attention_evidence"]["is_causal_proof"] = True
        p4 = tmp_path / "bad_causal_proof.json"
        p4.write_text(json.dumps(b4), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="is_causal_proof"):
            load_dashboard_store(explanations_json=p4)

        # Case E: initial_state_provenance in Test interval rejected
        b5 = json.loads(json.dumps(base_bundle))
        b5["initial_state_provenance"]["last_committed_time"] = float(TEST_START_TIME)
        p5 = tmp_path / "test_init_state.json"
        p5.write_text(json.dumps(b5), encoding="utf-8")
        with pytest.raises(DashboardTestBoundaryError):
            load_dashboard_store(explanations_json=p5)

    def test_duplicate_event_id_disambiguation_amendment2(self, tmp_path: Path) -> None:
        shared_id = "HeteroGAT_500_U_DUP_WK1_SRV1"
        a0 = _make_alert_record(
            event_id=shared_id, time_sec=500, rank=1, anomaly_score=3.0, stream_seq=0
        )
        a1 = _make_alert_record(
            event_id=shared_id, time_sec=500, rank=2, anomaly_score=3.0, stream_seq=1
        )
        alerts_path = _write_alerts_jsonl(tmp_path / "alerts_top1000.jsonl", [a0, a1])

        exp0 = _make_explanation_record(a0, edge_first_seen=10, edge_last_seen=100)
        exp1 = _make_explanation_record(a1, edge_first_seen=20, edge_last_seen=200)
        bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "explanations": [exp0, exp1],
            "attack_chains": [
                {
                    "chain_id": "chain_dup",
                    "confirmation_status": "correlative_candidate_only",
                    "is_confirmed_lateral_movement": False,
                    "start_time": 500,
                    "end_time": 500,
                    "duration_seconds": 0,
                    "event_count": 2,
                    "event_ids": [shared_id, shared_id],
                    "events": [
                        {
                            "event_id": shared_id,
                            "time": 500,
                            "day_index": 0,
                            "src_user": "U1@DOM1",
                            "src_computer": "C1",
                            "dst_computer": "C2",
                            "anomaly_score": 3.0,
                            "rank": 1,
                            "r1_relationship_status": "repeated_r1",
                        },
                        {
                            "event_id": shared_id,
                            "time": 500,
                            "day_index": 0,
                            "src_user": "U1@DOM1",
                            "src_computer": "C1",
                            "dst_computer": "C2",
                            "anomaly_score": 3.0,
                            "rank": 2,
                            "r1_relationship_status": "repeated_r1",
                        },
                    ],
                    "links": [],
                    "unique_users": ["U1@DOM1"],
                    "unique_hosts": ["C1", "C2"],
                    "min_anomaly_score": 3.0,
                    "max_anomaly_score": 3.0,
                    "relationship_novelty_summary": {"repeated_r1": 2},
                }
            ],
        }
        exp_path = tmp_path / "explanations.json"
        exp_path.write_text(json.dumps(bundle), encoding="utf-8")

        store = load_dashboard_store(alerts_jsonl=alerts_path, explanations_json=exp_path)
        # Omitting stream_seq on duplicate event_id must NOT pick arbitrarily
        amb = store.lookup_alert(shared_id)
        assert amb.found and amb.ambiguous and amb.detail is None
        assert len(amb.matching_alerts) == 2

        with _running_server(store) as srv:
            st_amb, _, body_amb = _http_request(f"{srv.url}/alerts/{shared_id}")
            assert st_amb == 200
            html_amb = body_amb.decode("utf-8")
            assert "Disambiguate Duplicate Event ID" in html_amb
            assert "Inspect Row (seq=0)" in html_amb
            assert "Inspect Row (seq=1)" in html_amb

            st_0, _, body_0 = _http_request(
                f"{srv.url}/alerts/detail?event_id={shared_id}&stream_seq=0"
            )
            st_1, _, body_1 = _http_request(
                f"{srv.url}/alerts/detail?event_id={shared_id}&stream_seq=1"
            )
            assert st_0 == 200 and st_1 == 200
            assert "stream_seq=0" in body_0.decode("utf-8")
            assert "stream_seq=1" in body_1.decode("utf-8")

            # Chain with distinct rank resolves stream_seq=0 and stream_seq=1 deterministically
            st_ch, _, body_ch = _http_request(f"{srv.url}/chains/chain_dup")
            assert st_ch == 200
            html_ch = body_ch.decode("utf-8")
            assert f"/alerts/detail?event_id={shared_id}&amp;stream_seq=0" in html_ch
            assert f"/alerts/detail?event_id={shared_id}&amp;stream_seq=1" in html_ch

        # When both explanations share rank=1 and no stream_seq is on chain event,
        # chain detail must link to DISAMBIGUATE rather than picking arbitrarily
        exp1_tie = _make_explanation_record(
            _make_alert_record(
                event_id=shared_id, time_sec=500, rank=1, anomaly_score=3.0, stream_seq=1
            ),
            edge_first_seen=20,
            edge_last_seen=200,
        )
        bundle_tie = json.loads(json.dumps(bundle))
        bundle_tie["explanations"] = [exp0, exp1_tie]
        bundle_tie["attack_chains"][0]["events"][1]["rank"] = 1
        tie_path = tmp_path / "explanations_tie.json"
        tie_path.write_text(json.dumps(bundle_tie), encoding="utf-8")
        store_tie = load_dashboard_store(explanations_json=tie_path)
        with _running_server(store_tie) as srv_tie:
            st_tie, _, body_tie = _http_request(f"{srv_tie.url}/chains/chain_dup")
            assert st_tie == 200
            assert "DISAMBIGUATE" in body_tie.decode("utf-8")

    def test_explicit_unavailable_vs_not_applicable_vs_no_findings_amendment3(
        self, tmp_path: Path
    ) -> None:
        # 1. Alerts-only mode: /chains and /mitre report Unavailable (NOT 0 findings)
        alerts_only_path = _write_alerts_jsonl(
            tmp_path / "alerts_top1000.jsonl",
            [_make_alert_record(event_id="ev-ao-1", time_sec=100, rank=1, anomaly_score=2.0)],
        )
        store_ao = load_dashboard_store(alerts_jsonl=alerts_only_path)
        assert store_ao.list_chains().availability_status == "unavailable_alerts_only"
        assert store_ao.get_mitre_overview().availability_status == "unavailable_alerts_only"
        with _running_server(store_ao) as srv:
            assert "Attack Chains Unavailable" in _http_request(f"{srv.url}/chains")[2].decode()
            assert (
                "Candidate MITRE Mappings Unavailable"
                in _http_request(f"{srv.url}/mitre")[2].decode()
            )
            detail_html = _http_request(f"{srv.url}/alerts/ev-ao-1")[2].decode()
            assert "Causal Graph Context Unavailable" in detail_html

        # 2. explanations.jsonl lacks bundle chains -> unavailable_jsonl_no_chains
        bundle_sage = _make_rich_m2_bundle(with_chains=False, with_mitre=False, arch="graphsage")
        bundle_sage["explanations"][0]["causal_graph_context"] = {
            "available": False,
            "status": "unavailable_post_alert_compact_state",
            "reconstruction_mode": "direct_pre_update_state",
            "as_of_strict_upper_bound": 400,
            "tracker_last_committed_time": 900.0,
            "reason": "Post-alert compact tracker state cannot isolate pre-update history.",
        }
        jsonl_path = tmp_path / "explanations.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(e) for e in bundle_sage["explanations"]) + "\n",
            encoding="utf-8",
        )
        store_jl = load_dashboard_store(explanations_jsonl=jsonl_path)
        assert store_jl.list_chains().availability_status == "unavailable_jsonl_no_chains"
        assert store_jl.get_mitre_overview().availability_status == "no_findings"
        with _running_server(store_jl) as srv:
            d_sage = _http_request(
                f"{srv.url}/alerts/detail?event_id=ev-chain-1&stream_seq=10"
            )[2].decode()
            assert "NOT APPLICABLE (GRAPHSAGE)" in d_sage
            assert "unavailable_post_alert_compact_state" in d_sage
            assert "Post-alert compact tracker state" in d_sage
            assert "No Candidate Findings" in d_sage

        # 3. Complete empty-findings explanations.json bundle -> no_findings
        json_nf = tmp_path / "explanations_nf.json"
        json_nf.write_text(json.dumps(bundle_sage), encoding="utf-8")
        store_nf = load_dashboard_store(explanations_json=json_nf)
        assert store_nf.list_chains().availability_status == "no_findings"

    def test_milestone2_xss_escaping_in_detail_chain_mitre_and_svgs(self, tmp_path: Path) -> None:
        xss = '<script>alert("m2xss")</script>'
        bundle = _make_rich_m2_bundle(with_chains=True, with_mitre=True, arch="gat")
        bundle["explanations"][0]["event"]["src_user"] = xss
        edge0 = bundle["explanations"][0]["causal_graph_context"]["subgraph"]["edges"][0]
        edge0["src_entity"] = xss
        bundle["explanations"][0]["mitre_attack_candidates"]["candidate_techniques"][0][
            "observed_evidence"
        ] = [xss]
        bundle["attack_chains"][0]["unique_users"] = [xss]
        bundle["attack_chains"][0]["events"][0]["src_user"] = xss

        exp_path = tmp_path / "xss_explanations.json"
        exp_path.write_text(json.dumps(bundle), encoding="utf-8")
        store = load_dashboard_store(explanations_json=exp_path)

        with _running_server(store) as srv:
            for route in (
                "/alerts/detail?event_id=ev-chain-1&stream_seq=10",
                "/chains",
                "/chains/chain_0001",
                "/mitre",
                "/provenance",
            ):
                st, _, body = _http_request(f"{srv.url}{route}")
                assert st == 200
                text = body.decode("utf-8")
                assert xss not in text


class TestPhase74Milestone2CorrectivePatch:
    def test_correction1_strict_as_of_upper_bound_validation(self, tmp_path: Path) -> None:
        base = _make_rich_m2_bundle(with_chains=False, with_mitre=False, arch="gat")

        # 1. available=True with missing as_of_strict_upper_bound -> reject
        b_missing = json.loads(json.dumps(base))
        del b_missing["explanations"][0]["causal_graph_context"]["as_of_strict_upper_bound"]
        p_missing = tmp_path / "missing_bound.json"
        p_missing.write_text(json.dumps(b_missing), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="as_of_strict_upper_bound"):
            load_dashboard_store(explanations_json=p_missing)

        # 2. available=True with null as_of_strict_upper_bound -> reject
        b_null = json.loads(json.dumps(base))
        b_null["explanations"][0]["causal_graph_context"]["as_of_strict_upper_bound"] = None
        p_null = tmp_path / "null_bound.json"
        p_null.write_text(json.dumps(b_null), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="as_of_strict_upper_bound"):
            load_dashboard_store(explanations_json=p_null)

        # 3. available=True with mismatched boundary -> reject
        b_mismatch = json.loads(json.dumps(base))
        b_mismatch["explanations"][0]["causal_graph_context"]["as_of_strict_upper_bound"] = 399
        p_mismatch = tmp_path / "mismatch_bound.json"
        p_mismatch.write_text(json.dumps(b_mismatch), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="mismatch"):
            load_dashboard_store(explanations_json=p_mismatch)

        # 4. available=False with legitimate unavailable status (even omitting upper bound) loads
        b_unavail = json.loads(json.dumps(base))
        b_unavail["explanations"][0]["causal_graph_context"] = {
            "available": False,
            "status": "unavailable_no_graph_state",
            "reconstruction_mode": "replay",
            "reason": "No graph tracker supplied.",
        }
        p_unavail = tmp_path / "unavail_ok.json"
        p_unavail.write_text(json.dumps(b_unavail), encoding="utf-8")
        store_u = load_dashboard_store(explanations_json=p_unavail)
        assert store_u.lookup_alert("ev-chain-1", stream_seq=10).detail is not None

        # 5. Same-timestamp leakage and inverted historical interval still reject
        b_same = json.loads(json.dumps(base))
        b_same["explanations"][0]["causal_graph_context"]["subgraph"]["edges"][0][
            "last_seen"
        ] = 400.0
        p_same = tmp_path / "same_ts.json"
        p_same.write_text(json.dumps(b_same), encoding="utf-8")
        with pytest.raises(DashboardIntegrityError, match="Causal violation"):
            load_dashboard_store(explanations_json=p_same)

    def test_correction2_duplicate_safe_attack_chain_svg_identity(self, tmp_path: Path) -> None:
        from graphsentinel.dashboard import build_attack_chain_svg

        dup_id = "HeteroGAT_500_UDUP_WK1_DC1"
        chain_resolved = {
            "chain_id": "chain_dup_seq",
            "confirmation_status": "correlative_candidate_only",
            "is_confirmed_lateral_movement": False,
            "start_time": 500,
            "end_time": 500,
            "duration_seconds": 0,
            "event_count": 3,
            "events": [
                {
                    "event_id": dup_id,
                    "stream_seq": 1,
                    "time": 500,
                    "day_index": 0,
                    "src_user": "UDUP",
                    "src_computer": "WK1",
                    "dst_computer": "DC1",
                    "anomaly_score": 3.0,
                    "rank": 1,
                    "r1_relationship_status": "repeated_r1",
                },
                {
                    "event_id": dup_id,
                    "stream_seq": 2,
                    "time": 500,
                    "day_index": 0,
                    "src_user": "UDUP",
                    "src_computer": "WK1",
                    "dst_computer": "DC1",
                    "anomaly_score": 2.5,
                    "rank": 2,
                    "r1_relationship_status": "repeated_r1",
                },
                {
                    "event_id": dup_id,
                    "stream_seq": 3,
                    "time": 500,
                    "day_index": 0,
                    "src_user": "UDUP",
                    "src_computer": "WK1",
                    "dst_computer": "DC1",
                    "anomaly_score": 2.0,
                    "rank": 3,
                    "r1_relationship_status": "first_seen_r1",
                },
            ],
            "links": [
                {
                    "from_event_id": dup_id,
                    "to_event_id": dup_id,
                    "from_stream_seq": 1,
                    "to_stream_seq": 3,
                    "from_time": 500,
                    "to_time": 500,
                    "delta_t_seconds": 0,
                    "link_types": ["shared_user", "shared_dst_host"],
                    "shared_entities": {"users": ["UDUP"], "dst_hosts": ["DC1"]},
                }
            ],
            "unique_users": ["UDUP"],
            "unique_hosts": ["WK1", "DC1"],
            "min_anomaly_score": 2.0,
            "max_anomaly_score": 3.0,
            "relationship_novelty_summary": {"first_seen_r1": 1, "repeated_r1": 2},
        }
        svg_ok = build_attack_chain_svg(chain_resolved)
        # All three duplicate-ID event instances preserved at distinct positions
        assert 'data-instance-idx="0"' in svg_ok and 'data-stream-seq="1"' in svg_ok
        assert 'data-instance-idx="1"' in svg_ok and 'data-stream-seq="2"' in svg_ok
        assert 'data-instance-idx="2"' in svg_ok and 'data-stream-seq="3"' in svg_ok
        # Link resolved accurately from instance 0 (x=85.0) to instance 2 (x=755.0)
        assert 'data-link-from-idx="0" data-link-to-idx="2"' in svg_ok
        assert 'data-from-x="85.0" data-to-x="755.0"' in svg_ok
        assert "Ambiguous link omitted" not in svg_ok

        # Ambiguous link omitting stream_seq across same-event_id same-time nodes must NOT guess
        chain_ambig = json.loads(json.dumps(chain_resolved))
        del chain_ambig["links"][0]["from_stream_seq"]
        del chain_ambig["links"][0]["to_stream_seq"]
        svg_ambig = build_attack_chain_svg(chain_ambig)
        assert 'data-instance-idx="0"' in svg_ambig
        assert 'data-instance-idx="2"' in svg_ambig
        assert "data-link-from-idx" not in svg_ambig
        assert "Ambiguous link omitted (not guessed)" in svg_ambig

        # Also verify end-to-end loading through ChainDetailView preserves resolved_stream_seq
        bundle = _make_rich_m2_bundle(with_chains=True, with_mitre=False, arch="gat")
        bundle["attack_chains"] = [chain_resolved]
        p = tmp_path / "dup_chain_bundle.json"
        p.write_text(json.dumps(bundle), encoding="utf-8")
        store = load_dashboard_store(explanations_json=p)
        ch_view = store.get_chain_detail("chain_dup_seq")
        assert ch_view is not None
        svg_view = build_attack_chain_svg(ch_view)
        assert 'data-link-from-idx="0" data-link-to-idx="2"' in svg_view
        assert 'data-from-x="85.0" data-to-x="755.0"' in svg_view

    def test_correction3_strict_attack_chain_record_validation(self, tmp_path: Path) -> None:
        base = _make_rich_m2_bundle(with_chains=True, with_mitre=False, arch="gat")
        base_chain = base["attack_chains"][0]

        def _assert_rejected(mutated_chain: dict[str, Any], name: str) -> None:
            b = json.loads(json.dumps(base))
            b["attack_chains"] = [mutated_chain]
            p = tmp_path / f"{name}.json"
            p.write_text(json.dumps(b), encoding="utf-8")
            with pytest.raises(DashboardIntegrityError):
                load_dashboard_store(explanations_json=p)

        # 1. events not a list
        c1 = json.loads(json.dumps(base_chain))
        c1["events"] = {"bad": "dict"}
        _assert_rejected(c1, "events_not_list")

        # 2. links not a list
        c2 = json.loads(json.dumps(base_chain))
        c2["links"] = "not-a-list"
        _assert_rejected(c2, "links_not_list")

        # 3. non-dict event entry
        c3 = json.loads(json.dumps(base_chain))
        c3["events"] = ["bad-event-entry"]
        _assert_rejected(c3, "non_dict_event")

        # 4. non-dict link entry
        c4 = json.loads(json.dumps(base_chain))
        c4["links"] = [42]
        _assert_rejected(c4, "non_dict_link")

        # 5. missing required event field (src_user)
        c5 = json.loads(json.dumps(base_chain))
        del c5["events"][0]["src_user"]
        _assert_rejected(c5, "missing_event_field")

        # 6. missing required link fields (from_event_id and link_types)
        c6 = json.loads(json.dumps(base_chain))
        del c6["links"][0]["from_event_id"]
        _assert_rejected(c6, "missing_link_from")

        c7 = json.loads(json.dumps(base_chain))
        del c7["links"][0]["link_types"]
        _assert_rejected(c7, "missing_link_types")

        # 7. valid existing chain record still loads cleanly
        p_ok = tmp_path / "valid_chain.json"
        p_ok.write_text(json.dumps(base), encoding="utf-8")
        store_ok = load_dashboard_store(explanations_json=p_ok)
        assert store_ok.get_chain_detail("chain_0001") is not None

    def test_final_identity_consistency_across_stream_seq_time_and_rank(self) -> None:
        from graphsentinel.dashboard import build_attack_chain_svg

        dup_id = "HeteroGAT_DUP_IDENTITY"
        base_events = [
            {
                "event_id": dup_id,
                "stream_seq": 10,
                "time": 500,
                "day_index": 0,
                "src_user": "U1",
                "src_computer": "WK1",
                "dst_computer": "DC1",
                "anomaly_score": 3.0,
                "rank": 1,
                "r1_relationship_status": "repeated_r1",
            },
            {
                "event_id": dup_id,
                "stream_seq": 20,
                "time": 600,
                "day_index": 0,
                "src_user": "U1",
                "src_computer": "WK1",
                "dst_computer": "DC2",
                "anomaly_score": 2.5,
                "rank": 2,
                "r1_relationship_status": "first_seen_r1",
            },
        ]

        # A. stream_seq identifies instance 0 (seq=10, t=500) while from_time=600 conflicts
        chain_bad_time = {
            "chain_id": "chain_bad_time",
            "events": base_events,
            "links": [
                {
                    "from_event_id": dup_id,
                    "to_event_id": dup_id,
                    "from_stream_seq": 10,
                    "to_stream_seq": 20,
                    "from_time": 600,
                    "to_time": 600,
                    "from_rank": 1,
                    "to_rank": 2,
                    "delta_t_seconds": 0,
                    "link_types": ["shared_user"],
                }
            ],
        }
        svg_bad_time = build_attack_chain_svg(chain_bad_time)
        assert "data-link-from-idx" not in svg_bad_time
        assert "Contradictory/unresolved link omitted (not guessed)" in svg_bad_time

        # B. stream_seq identifies instance 0 (seq=10, rank=1) while from_rank=2 conflicts
        chain_bad_rank = json.loads(json.dumps(chain_bad_time))
        chain_bad_rank["links"][0]["from_time"] = 500
        chain_bad_rank["links"][0]["from_rank"] = 2
        svg_bad_rank = build_attack_chain_svg(chain_bad_rank)
        assert "data-link-from-idx" not in svg_bad_rank
        assert "Contradictory/unresolved link omitted (not guessed)" in svg_bad_rank

        # C. stream_seq, time, and rank all agree -> correct link drawn
        chain_agree = json.loads(json.dumps(chain_bad_time))
        chain_agree["links"][0]["from_time"] = 500
        svg_agree = build_attack_chain_svg(chain_agree)
        assert 'data-link-from-idx="0" data-link-to-idx="1"' in svg_agree
        assert "omitted" not in svg_agree

        # D. Ambiguous duplicate endpoint (identical event_id, time, rank, no stream_seq) -> omitted
        chain_ambig = {
            "chain_id": "chain_ambig_dup",
            "events": [
                dict(base_events[0]),
                {**base_events[0], "stream_seq": 20},
            ],
            "links": [
                {
                    "from_event_id": dup_id,
                    "to_event_id": dup_id,
                    "from_time": 500,
                    "to_time": 500,
                    "from_rank": 1,
                    "to_rank": 1,
                    "delta_t_seconds": 0,
                    "link_types": ["shared_user"],
                }
            ],
        }
        svg_ambig = build_attack_chain_svg(chain_ambig)
        assert "data-link-from-idx" not in svg_ambig
        assert "Ambiguous link omitted (not guessed)" in svg_ambig

        # E. Non-duplicate link still renders cleanly
        chain_nondup = {
            "chain_id": "chain_nondup",
            "events": [
                {**base_events[0], "event_id": "ev-a"},
                {**base_events[1], "event_id": "ev-b"},
            ],
            "links": [
                {
                    "from_event_id": "ev-a",
                    "to_event_id": "ev-b",
                    "from_time": 500,
                    "to_time": 600,
                    "delta_t_seconds": 100,
                    "link_types": ["shared_user"],
                }
            ],
        }
        svg_nondup = build_attack_chain_svg(chain_nondup)
        assert 'data-link-from-idx="0" data-link-to-idx="1"' in svg_nondup
        assert "omitted" not in svg_nondup


class TestMilestone3DashboardFeatures:
    """Tests for Phase 7.4 M3 consistency, chain filtering, polish & demo."""

    def test_run_dir_discovers_highest_numeric_alerts_top_k(self, tmp_path: Path) -> None:
        r50 = [_make_alert_record(event_id="ev-top50", time_sec=100, rank=1, anomaly_score=1.0)]
        r100 = [_make_alert_record(event_id="ev-top100", time_sec=100, rank=1, anomaly_score=2.0)]
        r1000 = [_make_alert_record(event_id="ev-top1000", time_sec=100, rank=1, anomaly_score=3.0)]
        _write_alerts_jsonl(tmp_path / "alerts_top50.jsonl", r50)
        _write_alerts_jsonl(tmp_path / "alerts_top100.jsonl", r100)
        _write_alerts_jsonl(tmp_path / "alerts_top1000.jsonl", r1000)

        store = load_dashboard_store(run_dir=tmp_path)
        alerts_page = store.query_alerts(AlertFilterQuery())
        assert alerts_page.total_matching == 1
        assert alerts_page.alerts[0].event_id == "ev-top1000"
        assert store.provenance.artifacts[0].path.endswith("alerts_top1000.jsonl")

    def test_cross_artifact_consistency_distinguishes_all_categories(self, tmp_path: Path) -> None:
        sample = _make_sample_alerts()
        alerts_path = _write_alerts_jsonl(tmp_path / "alerts_top1000.jsonl", sample)

        # 1. Expected subset (2 of 5 alerts, matching metadata) -> not mismatch
        subset_bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "generated_at": "2026-12-26T10:00:00Z",
            "alerts_jsonl": str(alerts_path),
            "checkpoint_provenance": {
                "checkpoint_sha256": "a" * 64,
                "checkpoint_epoch": 2,
                "model_architecture": "gat",
            },
            "explanations": [
                _make_explanation_record(sample[0]),
                _make_explanation_record(sample[1]),
            ],
            "attack_chains": [],
        }
        subset_path = tmp_path / "exp_subset.json"
        subset_path.write_text(json.dumps(subset_bundle), encoding="utf-8")
        subset_store = load_dashboard_store(alerts_jsonl=alerts_path, explanations_json=subset_path)
        assert subset_store.provenance.consistency_status == "expected_subset"
        assert len(subset_store.query_alerts(AlertFilterQuery()).alerts) == 5
        warnings_sub = subset_store.provenance.consistency_warnings
        assert any(w.code == "expected_subset" for w in warnings_sub)
        assert not any(w.severity == "warning" for w in warnings_sub)

        # 2. Metadata unavailable -> never treated as mismatch
        no_meta_alerts = [
            {**r, "checkpoint_sha256": None, "checkpoint_epoch": None} for r in sample[:2]
        ]
        no_meta_alerts_path = _write_alerts_jsonl(tmp_path / "alerts_nometa.jsonl", no_meta_alerts)
        no_meta_bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "explanations": [_make_explanation_record(no_meta_alerts[0])],
            "attack_chains": [],
        }
        no_meta_exp_path = tmp_path / "exp_nometa.json"
        no_meta_exp_path.write_text(json.dumps(no_meta_bundle), encoding="utf-8")
        no_meta_store = load_dashboard_store(
            alerts_jsonl=no_meta_alerts_path, explanations_json=no_meta_exp_path
        )
        assert no_meta_store.provenance.consistency_status == "metadata_unavailable"
        assert not any(
            w.code == "metadata_mismatch" for w in no_meta_store.provenance.consistency_warnings
        )

        # 3. Actual metadata mismatch -> non-blocking warning visible on Overview & Provenance
        mismatch_rec = {
            **sample[0],
            "checkpoint_sha256": "b" * 64,
            "checkpoint_epoch": 9,
            "model_architecture": "graphsage",
            "model_name": "HeteroGraphSAGE",
        }
        mismatch_bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "checkpoint_provenance": {
                "checkpoint_sha256": "b" * 64,
                "checkpoint_epoch": 9,
                "model_architecture": "graphsage",
            },
            "explanations": [_make_explanation_record(mismatch_rec)],
            "attack_chains": [],
        }
        mismatch_path = tmp_path / "exp_mismatch.json"
        mismatch_path.write_text(json.dumps(mismatch_bundle), encoding="utf-8")
        mismatch_store = load_dashboard_store(
            alerts_jsonl=alerts_path, explanations_json=mismatch_path
        )
        assert mismatch_store.provenance.consistency_status == "metadata_mismatch"
        assert len(mismatch_store.query_alerts(AlertFilterQuery()).alerts) == 5
        warnings_mm = mismatch_store.provenance.consistency_warnings
        assert any(w.code == "metadata_mismatch" for w in warnings_mm)

        # 4. Zero overlap between non-empty artifacts -> non-blocking warning + preserves records
        other_rec = _make_alert_record(
            event_id="ev-unmatched", time_sec=350, rank=1, anomaly_score=5.0
        )
        zero_overlap_bundle = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "checkpoint_provenance": {
                "checkpoint_sha256": "a" * 64,
                "checkpoint_epoch": 2,
                "model_architecture": "gat",
            },
            "explanations": [_make_explanation_record(other_rec)],
            "attack_chains": [],
        }
        zero_path = tmp_path / "exp_zero_overlap.json"
        zero_path.write_text(json.dumps(zero_overlap_bundle), encoding="utf-8")
        zero_store = load_dashboard_store(alerts_jsonl=alerts_path, explanations_json=zero_path)
        assert zero_store.provenance.consistency_status == "zero_overlap"
        assert len(zero_store.query_alerts(AlertFilterQuery()).alerts) == 6
        assert any(w.code == "zero_overlap" for w in zero_store.provenance.consistency_warnings)

        with _running_server(mismatch_store) as srv:
            for route in ("/", "/provenance"):
                with urllib.request.urlopen(f"{srv.url}{route}", timeout=5.0) as resp:
                    html = resp.read().decode("utf-8")
                    assert "metadata_mismatch" in html
                    assert "Cross-Artifact Metadata Mismatch" in html

        with _running_server(zero_store) as srv:
            for route in ("/", "/provenance"):
                with urllib.request.urlopen(f"{srv.url}{route}", timeout=5.0) as resp:
                    html = resp.read().decode("utf-8")
                    assert "zero_overlap" in html
                    assert "Zero Alert-ID Overlap" in html

    def test_chain_filtering_sorting_pagination_and_malformed_params(self, tmp_path: Path) -> None:
        base_bundle = _make_rich_m2_bundle()
        # Create 3 distinct chains with ties on length=2 and deterministic chain_id tie-break
        c_alpha = dict(base_bundle["attack_chains"][0])
        c_beta = json.loads(json.dumps(c_alpha))
        c_alpha["chain_id"] = "chain_alpha"
        c_alpha["start_time"] = 400
        c_alpha["end_time"] = 700
        c_alpha["duration_seconds"] = 300
        c_alpha["links"][0]["link_types"] = ["shared_user"]
        c_alpha["unique_users"] = ["ALICE@CORP"]

        c_beta["chain_id"] = "chain_beta"
        c_beta["start_time"] = 400
        c_beta["end_time"] = 900
        c_beta["duration_seconds"] = 500
        c_beta["links"][0]["link_types"] = ["host_pivot_candidate"]
        c_beta["unique_users"] = ["BOB@CORP"]

        c_gamma = json.loads(json.dumps(c_alpha))
        c_gamma["chain_id"] = "chain_gamma_long"
        c_gamma["start_time"] = 100
        c_gamma["end_time"] = 250
        c_gamma["duration_seconds"] = 150
        c_gamma["event_count"] = 3
        c_gamma["events"].append({**c_gamma["events"][1], "event_id": "ev-chain-3", "time": 250})
        c_gamma["unique_users"] = ["CAROL@CORP"]

        base_bundle["attack_chains"] = [c_beta, c_alpha, c_gamma]
        bundle_path = tmp_path / "explanations_chains.json"
        bundle_path.write_text(json.dumps(base_bundle), encoding="utf-8")

        store = load_dashboard_store(explanations_json=bundle_path)
        # Backward-compatible list_chains()
        legacy = store.list_chains()
        assert legacy.availability_status == "available"
        assert len(legacy.chains) == 3

        # Default length_desc: 3-event chain first, then chain_id tie-break (alpha < beta)
        res = store.query_chains(ChainFilterQuery(sort="length_desc", page_size=2, page=1))
        assert [c.chain_id for c in res.chains] == ["chain_gamma_long", "chain_alpha"]
        assert res.has_next is True and res.total_pages == 2
        res_p2 = store.query_chains(ChainFilterQuery(sort="length_desc", page_size=2, page=2))
        assert [c.chain_id for c in res_p2.chains] == ["chain_beta"]

        # Filter by link_type, search, and min_events
        res_lt = store.query_chains(ChainFilterQuery(link_type="host_pivot_candidate"))
        assert [c.chain_id for c in res_lt.chains] == ["chain_beta"]
        res_min = store.query_chains(ChainFilterQuery(min_events=3))
        assert [c.chain_id for c in res_min.chains] == ["chain_gamma_long"]
        res_search = store.query_chains(ChainFilterQuery(search="ALICE@CORP"))
        assert [c.chain_id for c in res_search.chains] == ["chain_alpha"]

        # Malformed & out-of-range URL query params handled safely
        parsed_bad = parse_chain_filter_query(
            "page=-9&page_size=abc&min_events=-4&sort=invalid_sort"
        )
        assert parsed_bad.page == 1
        assert parsed_bad.min_events is None
        assert parsed_bad.sort == "length_desc"

        with _running_server(store, default_page_size=2) as srv:
            with urllib.request.urlopen(
                f"{srv.url}/chains?sort=length_desc&page=1&page_size=2", timeout=5.0
            ) as resp:
                html = resp.read().decode("utf-8")
                assert "chain_alpha" in html
                assert "chain_gamma_long" in html
                assert 'Page <span class="mono">1</span> of <span class="mono">2</span>' in html
            with urllib.request.urlopen(
                f"{srv.url}/chains?page=9999&page_size=bad&min_events=-10&sort=bad",
                timeout=5.0,
            ) as resp:
                assert resp.status == 200
            with urllib.request.urlopen(
                f"{srv.url}/chains?link_type=shared_user&min_events=2",
                timeout=5.0,
            ) as resp:
                html_f = resp.read().decode("utf-8")
                assert "chain_alpha" in html_f
                assert "chain_beta" not in html_f

    def test_templates_polish_and_healthz_scope(self, tmp_path: Path) -> None:
        bundle = _make_rich_m2_bundle()
        exp_path = tmp_path / "explanations.json"
        exp_path.write_text(json.dumps(bundle), encoding="utf-8")
        store = load_dashboard_store(explanations_json=exp_path)

        with _running_server(store) as srv:
            # base.html print CSS and fixed footer code tag
            with urllib.request.urlopen(f"{srv.url}/", timeout=5.0) as resp:
                home = resp.read().decode("utf-8")
                assert "@media print" in home
                assert "<code>labels_used=False</code>" in home
            # mitre.html clickable insufficient_telemetry links
            with urllib.request.urlopen(f"{srv.url}/mitre", timeout=5.0) as resp:
                mitre_html = resp.read().decode("utf-8")
                assert "Synthetic test omission for T1021." in mitre_html
                assert '/alerts/detail?event_id=ev-chain-1&amp;stream_seq=10' in mitre_html
            # chain_detail.html formatted shared_entities + clickable link endpoints
            with urllib.request.urlopen(f"{srv.url}/chains/chain_0001", timeout=5.0) as resp:
                cd_html = resp.read().decode("utf-8")
                assert "pivot_hosts: SRV01" in cd_html
                assert "{'users':" not in cd_html
                assert "/alerts/detail?event_id=ev-chain-1" in cd_html
            # provenance.html formatted checkpoint metadata
            with urllib.request.urlopen(f"{srv.url}/provenance", timeout=5.0) as resp:
                prov_html = resp.read().decode("utf-8")
                assert "arch=gat" in prov_html
                assert "{'checkpoint_epoch':" not in prov_html
            # /healthz preserves Milestone 1/2 contract (no unrequested route_count)
            with urllib.request.urlopen(f"{srv.url}/healthz", timeout=5.0) as resp:
                hz = json.loads(resp.read().decode("utf-8"))
                assert "route_count" not in hz
                assert hz["status"] == "ok"

    def test_synthetic_demo_runner_fails_closed_without_real_ckpt_and_runs_cleanly(
        self, tmp_path: Path
    ) -> None:
        from scripts.run_synthetic_dashboard_demo import run_synthetic_demo

        # Missing checkpoint must fail closed (must NEVER fabricate a fake trained checkpoint)
        with pytest.raises(FileNotFoundError, match="SYNTHETIC DEMONSTRATION aborted"):
            run_synthetic_demo(
                checkpoint_path=tmp_path / "does_not_exist.pt",
                standardizer_path=None,
                output_dir=tmp_path / "out_missing",
            )

        real_ckpt = Path(
            "local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt"
        )
        real_std = Path("models/edge_standardizer.pt")
        if real_ckpt.is_file() and real_std.is_file():
            demo_out = tmp_path / "real_ckpt_synth_demo"
            manifest = run_synthetic_demo(
                checkpoint_path=real_ckpt,
                standardizer_path=real_std,
                output_dir=demo_out,
                device="cpu",
                output_k=50,
            )
            assert manifest["notice"] == "SYNTHETIC DEMONSTRATION"
            assert manifest["labels_used"] is False
            assert manifest["evaluation_metrics_computed"] is False
            assert manifest["test_partition_protected"] is True
            assert manifest["loaded_alerts"] == 8
            assert manifest["consistency_status"] == "consistent"
            assert (demo_out / "explanations.json").is_file()
            assert (demo_out / "alerts_top50.jsonl").is_file()
            store = load_dashboard_store(run_dir=demo_out)
            assert store.provenance.labels_used is False
            assert store.provenance.synthetic_demo is not None
            assert store.provenance.synthetic_demo.notice == "SYNTHETIC DEMONSTRATION"
            assert store.get_overview().total_alerts == 8


class TestMilestone3FinalAuditCorrections:
    """Tests for Phase 7.4 Milestone 3 final source-audit corrections."""

    def test_synthetic_demo_manifest_banner_visibility_and_escaping(self, tmp_path: Path) -> None:
        run_synth = tmp_path / "synth_run"
        run_research = tmp_path / "research_run"
        run_synth.mkdir()
        run_research.mkdir()

        sample = _make_sample_alerts()[:2]
        bundle = _make_rich_m2_bundle()
        _write_alerts_jsonl(run_synth / "alerts_top50.jsonl", sample)
        (run_synth / "explanations.json").write_text(json.dumps(bundle), encoding="utf-8")
        _write_alerts_jsonl(run_research / "alerts_top1000.jsonl", sample)
        (run_research / "explanations.json").write_text(json.dumps(bundle), encoding="utf-8")

        manifest_payload = {
            "notice": "SYNTHETIC DEMONSTRATION",
            "disclaimer": "Synthetic disclaimer <script>alert('xss')</script>",
            "generated_at_utc": "2026-12-26T14:00:00Z",
            "labels_used": False,
            "evaluation_metrics_computed": False,
        }
        (run_synth / "SYNTHETIC_DEMO_MANIFEST.json").write_text(
            json.dumps(manifest_payload), encoding="utf-8"
        )

        # Synthetic run directory renders persistent banner across all HTML routes & escapes HTML
        synth_store = load_dashboard_store(run_dir=run_synth)
        assert synth_store.is_synthetic_demo is True
        assert synth_store.provenance.synthetic_demo is not None
        with _running_server(synth_store) as srv:
            for route in (
                "/",
                "/alerts",
                "/alerts/detail?event_id=ev-chain-1&stream_seq=10",
                "/chains",
                "/chains/chain_0001",
                "/mitre",
                "/provenance",
            ):
                with urllib.request.urlopen(f"{srv.url}{route}", timeout=5.0) as resp:
                    html = resp.read().decode("utf-8")
                    assert "SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS" in html
                    assert "Data is constructed synthetic pre-Test telemetry." in html
                    assert "No Red Team labels were used." in html
                    assert "No Recall@K, MRR or accuracy was measured." in html
                    assert "Outputs must not be interpreted as research evaluation results." in html
                    assert "<script>alert('xss')</script>" not in html
                    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html

        # Ordinary research run directory (manifest absent) must NOT show synthetic banner
        res_store = load_dashboard_store(run_dir=run_research)
        assert res_store.is_synthetic_demo is False
        assert res_store.provenance.synthetic_demo is None
        with _running_server(res_store) as srv:
            for route in ("/", "/alerts", "/chains", "/mitre", "/provenance"):
                with urllib.request.urlopen(f"{srv.url}{route}", timeout=5.0) as resp:
                    html = resp.read().decode("utf-8")
                    assert "SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS" not in html
                    assert "SYNTHETIC DEMO · NOT RESEARCH RESULTS" not in html

        # Manifest in run_synth must NOT affect direct file loading without run_dir
        direct_store = load_dashboard_store(
            alerts_jsonl=run_synth / "alerts_top50.jsonl",
            explanations_json=run_synth / "explanations.json",
        )
        assert direct_store.is_synthetic_demo is False

        # Tampered manifest must fail closed
        bad_dir = tmp_path / "bad_manifest_run"
        bad_dir.mkdir()
        (bad_dir / "SYNTHETIC_DEMO_MANIFEST.json").write_text(
            json.dumps({**manifest_payload, "labels_used": True}), encoding="utf-8"
        )
        with pytest.raises(DashboardIntegrityError, match="labels_used"):
            load_dashboard_store(run_dir=bad_dir)

        (bad_dir / "SYNTHETIC_DEMO_MANIFEST.json").write_text(
            json.dumps({**manifest_payload, "notice": "REAL EVAL"}), encoding="utf-8"
        )
        with pytest.raises(DashboardIntegrityError, match="notice"):
            load_dashboard_store(run_dir=bad_dir)

    def test_checkpoint_epoch_metadata_validation_variants(self, tmp_path: Path) -> None:
        from graphsentinel.dashboard.loader import _extract_source_meta_fields

        valid = _extract_source_meta_fields(
            [{"checkpoint_epoch": 0}, {"checkpoint_epoch": 4}],
            source_name="valid_test",
        )
        assert valid["checkpoint_epoch"] == {"0", "4"}

        for bad_val in (-1, True, False, 2.5, 1.0, "abc", "2"):
            with pytest.raises(DashboardIntegrityError, match="checkpoint_epoch"):
                _extract_source_meta_fields(
                    [{"checkpoint_epoch": bad_val}],
                    source_name="bad_epoch_test",
                )

            with pytest.raises(DashboardIntegrityError, match="checkpoint_epoch"):
                _extract_source_meta_fields(
                    [],
                    is_explanation=True,
                    bundle_ckpt={"checkpoint_epoch": bad_val},
                    source_name="bad_bundle_ckpt",
                )

            # End-to-end alerts loader must also reject malformed checkpoint_epoch
            sample = _make_sample_alerts()[:1]
            sample[0]["checkpoint_epoch"] = bad_val
            p = _write_alerts_jsonl(tmp_path / f"bad_epoch_{type(bad_val).__name__}.jsonl", sample)
            with pytest.raises(DashboardIntegrityError, match="checkpoint_epoch"):
                load_dashboard_store(alerts_jsonl=p)

    def test_chain_link_identity_strict_validation_and_resolution(self, tmp_path: Path) -> None:
        from graphsentinel.dashboard.loader import (
            ChainDetailView,
            ChainEventRef,
            _validate_attack_chain_record,
        )
        from graphsentinel.dashboard.server import (
            _build_chain_link_rows,
            _resolve_chain_link_event_ref,
        )

        ev1 = ChainEventRef(
            event_id="ev-dup",
            time=400,
            day_index=0,
            src_user="U1@DOM",
            src_computer="C1",
            dst_computer="C2",
            anomaly_score=4.0,
            rank=1,
            r1_relationship_status="first_seen_r1",
            resolved_stream_seq=10,
            is_ambiguous_id=False,
        )
        ev2 = ChainEventRef(
            event_id="ev-dup",
            time=400,
            day_index=0,
            src_user="U1@DOM",
            src_computer="C1",
            dst_computer="C3",
            anomaly_score=3.5,
            rank=2,
            r1_relationship_status="first_seen_r1",
            resolved_stream_seq=20,
            is_ambiguous_id=False,
        )
        ev_unique = ChainEventRef(
            event_id="ev-uniq",
            time=700,
            day_index=0,
            src_user="U1@DOM",
            src_computer="C2",
            dst_computer="C4",
            anomaly_score=3.8,
            rank=3,
            r1_relationship_status="repeated_r1",
            resolved_stream_seq=30,
            is_ambiguous_id=False,
        )
        events = (ev1, ev2, ev_unique)

        # Fractional timestamp -> fail closed (no truncation, no resolved link)
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-uniq", timestamp=700.9, stream_seq=30, rank=3
        ) == (None, "malformed")
        # Boolean timestamp -> fail closed
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-uniq", timestamp=True, stream_seq=30, rank=3
        ) == (None, "malformed")
        # Fractional rank -> fail closed
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-uniq", timestamp=700, stream_seq=30, rank=3.5
        ) == (None, "malformed")
        # Boolean stream_seq -> fail closed
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-uniq", timestamp=700, stream_seq=True, rank=3
        ) == (None, "malformed")
        # Contradictory identity (stream_seq=10 has rank=1, time=400; time=999 contradicts)
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-dup", timestamp=999, stream_seq=10, rank=1
        ) == (None, "contradictory")
        # Valid matching identity -> resolves strictly
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-dup", timestamp=400, stream_seq=10, rank=1
        ) == (10, "resolved")
        # Ambiguous duplicate without distinguishing rank/stream_seq -> remains ambiguous
        assert _resolve_chain_link_event_ref(
            events, event_id="ev-dup", timestamp=400, stream_seq=None, rank=None
        ) == (None, "ambiguous")

        # Verify chain_detail.html renders non-clickable UNRESOLVED state (never an <a> link)
        bad_chain = ChainDetailView(
            chain_id="chain_bad_links",
            confirmation_status="correlative_candidate_only",
            is_confirmed_lateral_movement=False,
            start_time=400,
            end_time=700,
            duration_seconds=300,
            event_count=2,
            events=(ev1, ev_unique),
            links=(
                {
                    "from_event_id": "ev-dup",
                    "to_event_id": "ev-uniq",
                    "from_stream_seq": 10,
                    "from_time": 999,
                    "to_stream_seq": True,
                    "to_time": 700.5,
                    "delta_t_seconds": 300,
                    "link_types": ["shared_user"],
                    "shared_entities": {"users": ["U1@DOM"]},
                },
            ),
            unique_users=("U1@DOM",),
            unique_hosts=("C1", "C2", "C4"),
            min_anomaly_score=3.8,
            max_anomaly_score=4.0,
            relationship_novelty_summary={
                "first_seen_r1": 1,
                "repeated_r1": 1,
                "unknown_without_state": 0,
            },
        )
        rows = _build_chain_link_rows(bad_chain)
        assert rows[0]["from_status"] == "contradictory"
        assert rows[0]["to_status"] == "malformed"

        from graphsentinel.dashboard.server import create_jinja_env

        html_out = (
            create_jinja_env()
            .get_template("chain_detail.html")
            .render(
                page_title="Test Chain",
                active_nav="chains",
                coverage_badge="coverage_verified",
                synthetic_demo=None,
                chain=bad_chain,
                chain_svg="<svg/>",
                link_rows=rows,
            )
        )
        assert "UNRESOLVED (CONTRADICTORY)" in html_out
        assert "UNRESOLVED (MALFORMED)" in html_out
        assert "from_event_id=ev-dup" not in html_out
        assert 'href="/alerts/detail?event_id=ev-uniq"' not in html_out

        # Loader validation rejects malformed link fields in JSON bundles
        base_bundle = _make_rich_m2_bundle()
        base_chain = base_bundle["attack_chains"][0]
        for bad_patch in (
            {"from_time": 400.5},
            {"to_time": True},
            {"from_rank": 1.5},
            {"from_stream_seq": False},
        ):
            bad_c = json.loads(json.dumps(base_chain))
            bad_c["links"][0].update(bad_patch)
            with pytest.raises(DashboardIntegrityError):
                _validate_attack_chain_record(bad_c, 0, "test_bad_link")




