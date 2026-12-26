"""Tests for Phase 7.2 GraphSentinel CLI (synthetic fixtures only)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from graphsentinel.cli import (
    EXIT_DEVICE,
    EXIT_INTEGRITY,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_TEST_BOUNDARY,
    EXIT_USAGE,
    main,
)
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.rng_state import (
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
    serialize_torch_generator_v14,
)
from graphsentinel.graph.schema import ALL_RELATIONS
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CheckpointManager, GNNCheckpoint
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.reproducibility import capture_rng_state
from graphsentinel.training.stream_cache import build_d4_event_shards


def _ev(
    t: int,
    user: str,
    src: str,
    dst: str,
    *,
    orientation: str = "LogOn",
) -> AuthEvent:
    return AuthEvent(
        time=t,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type="Kerberos",
        logon_type="Network",
        orientation=orientation,
        result="Success",
    )


def _format_lanl_line(ev: AuthEvent) -> str:
    return (
        f"{ev.time},{ev.src_user},{ev.dst_user},{ev.src_computer},{ev.dst_computer},"
        f"{ev.auth_type},{ev.logon_type},{ev.orientation},{ev.result}"
    )


def _make_fitted_standardizer(train_end_time: float = 691200.0) -> EdgeFeatureStandardizer:
    std = EdgeFeatureStandardizer(train_end_time=train_end_time)
    torch.manual_seed(7)
    for rel in ALL_RELATIONS:
        obs = torch.rand((12, 4), dtype=torch.float32) + 0.1
        std.update(rel, obs, query_time=10.0)
    std.finalize()
    std.eval()
    return std


def _make_synthetic_checkpoint(
    tmp_path: Path,
    *,
    arch: str = "graphsage",
    with_standardizer: bool = True,
    train_end_time: float = 691200.0,
    seed: int = 42,
) -> tuple[Path, Path | None]:
    torch.manual_seed(seed)
    std: EdgeFeatureStandardizer | None = None
    std_path: Path | None = None
    if with_standardizer:
        std = _make_fitted_standardizer(train_end_time=train_end_time)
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
        standardizer_path=str(std_path) if std_path is not None else None,
        seed=seed,
    )
    if arch == "graphsage":
        model: Any = HeteroGraphSAGE(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            edge_standardizer=std,
        )
    else:
        model = HeteroGAT(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            head_dim=cfg.head_dim,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            negative_slope=cfg.negative_slope,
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
        model_state_dict=model.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={"state": {}, "param_groups": []},
        scheduler_state_dict=None,
        epoch=1,
        global_step=10,
        best_metric_value=0.25,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states=capture_rng_state(),
        standardizer_provenance=std.provenance_metadata if std is not None else None,
        neg_sampler_rng_state=serialize_torch_generator_v14(
            gen,
            seed=seed,
            backend=TORCH_LEGACY_BACKEND,
            rng_algorithm=TORCH_GENERATOR_ALGORITHM,
        ),
    )
    mgr = CheckpointManager(tmp_path / f"ckpt_{arch}")
    return mgr.save(ckpt, is_best=True), std_path


def _run_module_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    return subprocess.run(
        [sys.executable, "-m", "graphsentinel", *cli_args],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestPhase72CLI:
    def test_help_and_python_m_entrypoint(self) -> None:
        assert main(["--help"]) == EXIT_OK
        for subcmd in ("validate", "score", "replay", "alerts", "status"):
            assert main([subcmd, "--help"]) == EXIT_OK

        proc = _run_module_cli("--help")
        assert proc.returncode == 0
        assert "validate" in proc.stdout
        assert "score" in proc.stdout
        assert "replay" in proc.stdout
        assert "alerts" in proc.stdout
        assert "status" in proc.stdout

    @pytest.mark.parametrize("arch", ["graphsage", "gat"])
    def test_validate_graphsage_and_gat_plus_device_and_error_codes(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        arch: str,
    ) -> None:
        ckpt_path, std_path = _make_synthetic_checkpoint(
            tmp_path, arch=arch, with_standardizer=True
        )
        assert std_path is not None

        code = main(
            [
                "--format",
                "json",
                "validate",
                "--checkpoint",
                str(ckpt_path),
                "--standardizer-path",
                str(std_path),
                "--device",
                "auto",
            ]
        )
        assert code == EXIT_OK
        out = json.loads(capsys.readouterr().out)
        assert out["valid"] is True
        assert out["model_architecture"] == arch
        assert out["checkpoint_schema_version"] == "1.4"
        assert out["checkpoint_epoch"] == 1
        assert len(out["checkpoint_sha256"]) == 64
        assert out["standardizer_loaded"] is True
        assert len(out["standardizer_sha256"]) == 64
        assert out["labels_used"] is False
        assert out["detection_metrics_computed"] is False

        # CPU automatic fallback when CUDA unavailable
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert (
            main(
                [
                    "--format",
                    "json",
                    "validate",
                    "--checkpoint",
                    str(ckpt_path),
                    "--device",
                    "auto",
                ]
            )
            == EXIT_OK
        )
        auto_out = json.loads(capsys.readouterr().out)
        assert auto_out["device"] == "cpu"

        # Explicit unavailable CUDA must return exit code 6
        assert main(["validate", "--checkpoint", str(ckpt_path), "--device", "cuda"]) == EXIT_DEVICE
        _ = capsys.readouterr()
        assert (
            main(["validate", "--checkpoint", str(ckpt_path), "--device", "cuda:9"]) == EXIT_DEVICE
        )
        _ = capsys.readouterr()

        # Missing checkpoint -> exit code 3; malformed file -> exit code 4
        assert main(["validate", "--checkpoint", str(tmp_path / "missing.pt")]) == EXIT_NOT_FOUND
        _ = capsys.readouterr()
        bad_ckpt = tmp_path / "corrupt.pt"
        bad_ckpt.write_bytes(b"not a pytorch checkpoint")
        assert main(["validate", "--checkpoint", str(bad_ckpt)]) == EXIT_INTEGRITY
        _ = capsys.readouterr()

        # Standardizer train_end_time != D4 without opt-out -> exit code 4; with opt-out -> 0
        non_d4_ckpt, non_d4_std = _make_synthetic_checkpoint(
            tmp_path / "nond4", arch=arch, with_standardizer=True, train_end_time=500.0
        )
        assert non_d4_std is not None
        assert (
            main(
                [
                    "validate",
                    "--checkpoint",
                    str(non_d4_ckpt),
                    "--standardizer-path",
                    str(non_d4_std),
                ]
            )
            == EXIT_INTEGRITY
        )
        _ = capsys.readouterr()
        assert (
            main(
                [
                    "validate",
                    "--checkpoint",
                    str(non_d4_ckpt),
                    "--standardizer-path",
                    str(non_d4_std),
                    "--no-strict-d4-standardizer",
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()

    def test_score_raw_binary_max_events_and_overwrite_protection(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ckpt_path, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", with_standardizer=False
        )
        events = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(10, "U2@DOM1", "C2", "C3"),
            _ev(10, "U3@DOM1", "C3", "C4"),
            _ev(10, "U1@DOM1", "C2", "C4"),
            _ev(20, "U1@DOM1", "C1", "C3"),
            _ev(20, "U2@DOM1", "C1", "C4"),
            _ev(20, "U3@DOM1", "C2", "C1"),
            _ev(20, "U4@DOM1", "C4", "C1"),
            _ev(30, "U1@DOM1", "C3", "C2"),
            _ev(700000, "U1@DOM1", "C1", "C2"),
        ]
        raw_path = tmp_path / "synthetic_auth.txt"
        raw_path.write_text(
            "\n".join(_format_lanl_line(e) for e in events) + "\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "cache"
        build_d4_event_shards(raw_path, cache_dir, verify_source=False)

        # 1. Score raw stream via --output-dir + subprocess python -m graphsentinel
        run_dir = tmp_path / "run_raw"
        proc = _run_module_cli(
            "--format",
            "json",
            "score",
            "--checkpoint",
            str(ckpt_path),
            "--input",
            str(raw_path),
            "--device",
            "cpu",
            "--output-dir",
            str(run_dir),
            "--output-k",
            "100",
        )
        assert proc.returncode == 0, proc.stderr
        raw_res = json.loads(proc.stdout)
        assert raw_res["metrics"]["scored_events"] == 10
        assert raw_res["labels_used"] is False
        assert raw_res["detection_metrics_computed"] is False
        assert (run_dir / "alerts_top100.jsonl").exists()
        assert (run_dir / "inference_metrics.json").exists()

        # 2. Overwrite guard preflights BEFORE running inference
        sentinel = run_dir / "alerts_top100.jsonl"
        old_bytes = sentinel.read_bytes()
        assert (
            main(
                [
                    "score",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_path),
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(run_dir),
                    "--output-k",
                    "100",
                ]
            )
            == EXIT_USAGE
        )
        _ = capsys.readouterr()
        assert sentinel.read_bytes() == old_bytes

        # 3. Binary shard input with timestamp-atomic --max-events
        out_bin_jsonl = tmp_path / "bin_alerts.jsonl"
        out_bin_metrics = tmp_path / "bin_metrics.json"
        code = main(
            [
                "--format",
                "json",
                "score",
                "--checkpoint",
                str(ckpt_path),
                "--stream-cache-dir",
                str(cache_dir),
                "--split",
                "train",
                "--batch-size",
                "2",
                "--max-events",
                "6",
                "--device",
                "cpu",
                "--output-jsonl",
                str(out_bin_jsonl),
                "--output-metrics",
                str(out_bin_metrics),
            ]
        )
        assert code == EXIT_OK
        bin_res = json.loads(capsys.readouterr().out)
        # Group t=10 has 4 events, multi-slice t=20 has 4 -> atomic upper bound finishes 8 events
        assert bin_res["metrics"]["scored_events"] == 8
        assert bin_res["metrics"]["eligible_logon_events"] == 8
        assert bin_res["metrics"]["timestamps_committed"] == 2
        assert bin_res["metrics"]["max_events_limit"] == 6
        assert bin_res["metrics"]["stopped_by_max_events"] is True
        lines = out_bin_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 8

    def test_replay_save_restore_prefix_and_exclusivity(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ckpt_path, _ = _make_synthetic_checkpoint(tmp_path, arch="gat", with_standardizer=False)
        prefix_events = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(20, "U2@DOM1", "C2", "C3"),
            _ev(30, "U1@DOM1", "C3", "C1"),
        ]
        target_events = [
            _ev(40, "U1@DOM1", "C1", "C3"),
            _ev(50, "U3@DOM1", "C4", "C2"),
        ]
        prefix_file = tmp_path / "prefix.txt"
        target_file = tmp_path / "target.txt"
        full_file = tmp_path / "full.txt"
        prefix_file.write_text(
            "\n".join(_format_lanl_line(e) for e in prefix_events) + "\n", encoding="utf-8"
        )
        target_file.write_text(
            "\n".join(_format_lanl_line(e) for e in target_events) + "\n", encoding="utf-8"
        )
        full_file.write_text(
            "\n".join(_format_lanl_line(e) for e in (prefix_events + target_events)) + "\n",
            encoding="utf-8",
        )

        # Run A: replay prefix & save state atomically, then restore and replay target
        saved_state = tmp_path / "end_state.pt"
        target_jsonl_a = tmp_path / "target_a.jsonl"
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(prefix_file),
                    "--device",
                    "cpu",
                    "--seed",
                    "99",
                    "--save-end-graph-state",
                    str(saved_state),
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()
        assert saved_state.exists()

        # Overwrite protection applies to --save-end-graph-state
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(prefix_file),
                    "--device",
                    "cpu",
                    "--save-end-graph-state",
                    str(saved_state),
                ]
            )
            == EXIT_USAGE
        )
        _ = capsys.readouterr()

        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(target_file),
                    "--initial-graph-state",
                    str(saved_state),
                    "--device",
                    "cpu",
                    "--seed",
                    "99",
                    "--output-jsonl",
                    str(target_jsonl_a),
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()

        # Run B: replay target using distinct --prefix-history
        target_jsonl_b = tmp_path / "target_b.jsonl"
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(target_file),
                    "--prefix-history",
                    str(prefix_file),
                    "--device",
                    "cpu",
                    "--seed",
                    "99",
                    "--output-jsonl",
                    str(target_jsonl_b),
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()

        # Run C: contiguous replay from scratch
        full_jsonl = tmp_path / "full.jsonl"
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(full_file),
                    "--device",
                    "cpu",
                    "--seed",
                    "99",
                    "--output-jsonl",
                    str(full_jsonl),
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()

        a_recs = [json.loads(x) for x in target_jsonl_a.read_text(encoding="utf-8").splitlines()]
        b_recs = [json.loads(x) for x in target_jsonl_b.read_text(encoding="utf-8").splitlines()]
        c_recs = [
            json.loads(x)
            for x in full_jsonl.read_text(encoding="utf-8").splitlines()
            if json.loads(x)["time"] >= 40
        ]
        a_scores = sorted((r["event_id"], r["anomaly_score"]) for r in a_recs)
        b_scores = sorted((r["event_id"], r["anomaly_score"]) for r in b_recs)
        c_scores = sorted((r["event_id"], r["anomaly_score"]) for r in c_recs)
        assert a_scores == b_scores == c_scores

        # Keep prefix history distinct from initial graph-state restoration -> exit code 2
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(target_file),
                    "--initial-graph-state",
                    str(saved_state),
                    "--prefix-history",
                    str(prefix_file),
                ]
            )
            == EXIT_USAGE
        )
        _ = capsys.readouterr()

        # Non-monotonic prefix history violates chronology -> exit code 4
        bad_prefix = tmp_path / "bad_prefix.txt"
        bad_prefix.write_text(
            "\n".join(
                [
                    _format_lanl_line(_ev(30, "U1@DOM1", "C1", "C2")),
                    _format_lanl_line(_ev(10, "U1@DOM1", "C1", "C2")),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(target_file),
                    "--prefix-history",
                    str(bad_prefix),
                    "--device",
                    "cpu",
                ]
            )
            == EXIT_INTEGRITY
        )
        _ = capsys.readouterr()

    def test_test_boundary_rejection_and_allowed_max_time(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ckpt_path, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", with_standardizer=False
        )
        raw_path = tmp_path / "mixed_auth.txt"
        events = [
            _ev(100, "U_PRE@DOM1", "C1", "C2", orientation="LogOn"),
            _ev(1036800, "U_TEST_OFF@DOM1", "C3", "C4", orientation="LogOff"),
            _ev(1050000, "U_TEST_ON@DOM1", "C5", "C6", orientation="LogOn"),
        ]
        raw_path.write_text(
            "\n".join(_format_lanl_line(e) for e in events) + "\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "mixed_cache"
        build_d4_event_shards(raw_path, cache_dir, verify_source=False)

        # 1. --split test and --prefix-split test exit cleanly with code 5
        assert (
            main(
                [
                    "score",
                    "--checkpoint",
                    str(ckpt_path),
                    "--stream-cache-dir",
                    str(cache_dir),
                    "--split",
                    "test",
                ]
            )
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_path),
                    "--prefix-history",
                    str(cache_dir),
                    "--prefix-split",
                    "test",
                ]
            )
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()

        # 2. Time window overlapping Test -> exit code 5
        assert (
            main(
                [
                    "score",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_path),
                    "--min-time",
                    "1036800",
                    "--max-time",
                    "1040000",
                ]
            )
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()

        # 3. Unwindowed raw file containing Test LogOn/LogOff -> exit code 5
        raw_only_logoff = tmp_path / "test_logoff.txt"
        raw_only_logoff.write_text(
            "\n".join(_format_lanl_line(e) for e in events[:2]) + "\n", encoding="utf-8"
        )
        assert (
            main(
                [
                    "score",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_only_logoff),
                    "--device",
                    "cpu",
                ]
            )
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()

        # 4. --max-time 1036800 is an allowed exclusive boundary
        out_json = tmp_path / "pre_test_metrics.json"
        code = main(
            [
                "--format",
                "json",
                "score",
                "--checkpoint",
                str(ckpt_path),
                "--input",
                str(raw_path),
                "--max-time",
                "1036800",
                "--device",
                "cpu",
                "--output-metrics",
                str(out_json),
            ]
        )
        assert code == EXIT_OK
        res = json.loads(capsys.readouterr().out)
        assert res["metrics"]["scored_events"] == 1

        # 5. Test-contaminated restored graph state -> exit code 5; malformed -> exit code 4
        bad_tracker = TemporalGraphTracker(compact_mode=True)
        bad_tracker.stage_event(1036800.0, "U1@DOM1", "C1", "C2")
        bad_tracker.commit_timestamp_batch(1036800.0)
        contaminated_pt = tmp_path / "contaminated.pt"
        torch.save(bad_tracker.to_state_dict(), contaminated_pt)
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_path),
                    "--max-time",
                    "1036800",
                    "--initial-graph-state",
                    str(contaminated_pt),
                    "--device",
                    "cpu",
                ]
            )
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()

        unverifiable_pt = tmp_path / "unverifiable.pt"
        sd = bad_tracker.to_state_dict()
        del sd["edge_history"]
        torch.save(sd, unverifiable_pt)
        assert (
            main(
                [
                    "replay",
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(raw_path),
                    "--max-time",
                    "1036800",
                    "--initial-graph-state",
                    str(unverifiable_pt),
                    "--device",
                    "cpu",
                ]
            )
            == EXIT_INTEGRITY
        )
        _ = capsys.readouterr()

    def test_alerts_validation_topk_filtering_redaction_and_status(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ckpt_path, std_path = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", with_standardizer=True
        )
        assert std_path is not None

        # Create multi-day synthetic alert JSONL file (day 0: 120 alerts, day 1: 80 alerts)
        alerts_path = tmp_path / "alerts_top1000.jsonl"
        recs: list[dict[str, Any]] = []
        for day, count in ((0, 120), (1, 80)):
            for rank in range(1, count + 1):
                compat = -float(count - rank + 1)
                anom = -compat
                t_val = day * 86400 + rank * 10
                recs.append(
                    {
                        "time": t_val,
                        "day_index": day,
                        "split": "VAL" if day >= 8 else "TRAIN",
                        "src_user": f"SECRET_USER_{day}_{rank}@DOM1",
                        "dst_user": f"SECRET_USER_{day}_{rank}@DOM1",
                        "src_computer": f"SECRET_SRC_{rank}",
                        "dst_computer": f"SECRET_DST_{rank}",
                        "auth_type": "Kerberos",
                        "logon_type": "Network",
                        "orientation": "LogOn",
                        "result": "Success",
                        "modality_mask": [1, 0, 0],
                        "event_id": f"HeteroGraphSAGE_{t_val}_U_C1_C2",
                        "stream_seq": rank,
                        "line_no": rank,
                        "model_name": "HeteroGraphSAGE",
                        "model_architecture": "graphsage",
                        "checkpoint_path": str(ckpt_path),
                        "checkpoint_sha256": "deadbeef",
                        "checkpoint_schema_version": "1.4",
                        "checkpoint_epoch": 1,
                        "compatibility_score": compat,
                        "anomaly_score": anom,
                        "score_direction": "higher_is_more_anomalous",
                        "rank": rank,
                        "in_budgets": [b for b in (50, 100, 500, 1000) if rank <= b],
                    }
                )
        alerts_path.write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in recs) + "\n",
            encoding="utf-8",
        )

        # Restrict K to {50, 100, 500, 1000}: non-budget K rejected by argparse (exit 2)
        assert main(["alerts", "--input", str(alerts_path), "--k", "25"]) == EXIT_USAGE
        _ = capsys.readouterr()

        # Default alerts summary must not expose user/host identifiers
        exported_k50 = tmp_path / "alerts_k50.jsonl"
        assert (
            main(
                [
                    "alerts",
                    "--input",
                    str(alerts_path),
                    "--k",
                    "50",
                    "--export",
                    str(exported_k50),
                ]
            )
            == EXIT_OK
        )
        out_text = capsys.readouterr().out
        assert "SECRET_USER_" not in out_text
        assert "SECRET_SRC_" not in out_text
        assert "SECRET_DST_" not in out_text
        exported_recs = [
            json.loads(line) for line in exported_k50.read_text(encoding="utf-8").splitlines()
        ]
        assert len(exported_recs) == 100  # 50 for day 0 + 50 for day 1
        assert all(r["rank"] <= 50 for r in exported_recs)

        # Test all allowed K values + --day filtering + export overwrite protection
        for k_val, exp_day0 in ((50, 50), (100, 100), (500, 120), (1000, 120)):
            assert (
                main(
                    [
                        "--format",
                        "json",
                        "alerts",
                        "--input",
                        str(alerts_path),
                        "--k",
                        str(k_val),
                        "--day",
                        "0",
                    ]
                )
                == EXIT_OK
            )
            k_out = json.loads(capsys.readouterr().out)
            assert k_out["filtered_records_total"] == exp_day0

        assert (
            main(
                [
                    "alerts",
                    "--input",
                    str(alerts_path),
                    "--k",
                    "50",
                    "--export",
                    str(exported_k50),
                ]
            )
            == EXIT_USAGE
        )
        _ = capsys.readouterr()

        # Corrupted JSONL line -> exit code 4
        bad_alerts = tmp_path / "bad_alerts.jsonl"
        bad_alerts.write_text('{"time": 10, "anomaly_score": 1.0}\n', encoding="utf-8")
        assert main(["alerts", "--input", str(bad_alerts)]) == EXIT_INTEGRITY
        _ = capsys.readouterr()

        # Status on run outputs & checkpoint metadata
        run_dir = tmp_path / "status_run"
        events = [_ev(10, "U1@DOM1", "C1", "C2"), _ev(20, "U2@DOM1", "C2", "C3")]
        raw_path = tmp_path / "status_raw.txt"
        raw_path.write_text(
            "\n".join(_format_lanl_line(e) for e in events) + "\n", encoding="utf-8"
        )
        assert (
            main(
                [
                    "score",
                    "--checkpoint",
                    str(ckpt_path),
                    "--standardizer-path",
                    str(std_path),
                    "--input",
                    str(raw_path),
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            == EXIT_OK
        )
        _ = capsys.readouterr()

        assert main(["status"]) == EXIT_USAGE
        _ = capsys.readouterr()

        assert (
            main(
                [
                    "--format",
                    "json",
                    "status",
                    "--checkpoint",
                    str(ckpt_path),
                    "--standardizer-path",
                    str(std_path),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            == EXIT_OK
        )
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["checkpoint"]["schema_version"] == "1.4"
        assert st_out["standardizer"]["is_fitted"] is True
        assert st_out["inference_metrics"]["operational_metrics"]["scored_events"] == 2
        assert st_out["alerts_file"]["alert_count"] == 2
        assert st_out["labels_used"] is False
        assert st_out["detection_metrics_computed"] is False
        assert math.isclose(st_out["checkpoint"]["stored_training_best_metric_value"], 0.25)

    def test_alerts_and_status_strict_original_ordering_validation(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def _rec(
            *,
            day: int,
            rank: int,
            anom: float,
            t_offset: int = 10,
            user: str = "U1@DOM1",
            src: str = "C1",
            dst: str = "C2",
            event_id: str | None = None,
        ) -> dict[str, Any]:
            t_val = day * 86400 + t_offset
            return {
                "time": t_val,
                "day_index": day,
                "split": "VAL" if day >= 8 else "TRAIN",
                "src_user": user,
                "dst_user": user,
                "src_computer": src,
                "dst_computer": dst,
                "auth_type": "Kerberos",
                "logon_type": "Network",
                "orientation": "LogOn",
                "result": "Success",
                "modality_mask": [1, 0, 0],
                "event_id": event_id or f"HeteroGraphSAGE_{t_val}_{user}_{src}_{dst}",
                "stream_seq": rank,
                "line_no": rank,
                "model_name": "HeteroGraphSAGE",
                "model_architecture": "graphsage",
                "checkpoint_path": "ckpt.pt",
                "checkpoint_sha256": "abc",
                "checkpoint_schema_version": "1.4",
                "checkpoint_epoch": 1,
                "compatibility_score": -anom,
                "anomaly_score": anom,
                "score_direction": "higher_is_more_anomalous",
                "rank": rank,
                "in_budgets": [50, 100, 500, 1000],
            }

        def _write_jsonl(name: str, rows: list[dict[str, Any]]) -> Path:
            p = tmp_path / name
            p.write_text(
                "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n",
                encoding="utf-8",
            )
            return p

        # 1. Correctly ordered multi-day file with daily rank reset and canonical tie-breaks
        valid_rows = [
            _rec(day=0, rank=1, anom=10.0, t_offset=50, user="U2@DOM1"),
            _rec(day=0, rank=2, anom=5.0, t_offset=10, user="U1@DOM1"),
            _rec(day=0, rank=3, anom=5.0, t_offset=10, user="U2@DOM1"),
            _rec(day=2, rank=1, anom=8.0, t_offset=20, user="U1@DOM1"),
            _rec(day=2, rank=2, anom=8.0, t_offset=30, user="U1@DOM1"),
        ]
        valid_p = _write_jsonl("valid_multiday.jsonl", valid_rows)
        assert main(["--format", "json", "alerts", "--input", str(valid_p)]) == EXIT_OK
        valid_out = json.loads(capsys.readouterr().out)
        assert valid_out["source_records_total"] == 5
        assert valid_out["daily_summary"]["0"]["count"] == 3
        assert valid_out["daily_summary"]["2"]["count"] == 2
        assert main(["--format", "json", "status", "--alerts-jsonl", str(valid_p)]) == EXIT_OK
        _ = capsys.readouterr()

        # 2. Bad cases that must all be rejected with EXIT_INTEGRITY (4) in BOTH alerts & status
        invalid_cases: list[tuple[str, list[dict[str, Any]]]] = [
            (
                "reversed_within_day.jsonl",
                [valid_rows[1], valid_rows[0]],
            ),
            (
                "reversed_days.jsonl",
                [
                    _rec(day=2, rank=1, anom=8.0),
                    _rec(day=0, rank=1, anom=10.0),
                ],
            ),
            (
                "interleaved_days.jsonl",
                [
                    _rec(day=0, rank=1, anom=10.0),
                    _rec(day=1, rank=1, anom=9.0),
                    _rec(day=0, rank=2, anom=8.0),
                ],
            ),
            (
                "duplicate_ranks.jsonl",
                [
                    _rec(day=0, rank=1, anom=10.0, t_offset=10),
                    _rec(day=0, rank=1, anom=9.0, t_offset=20),
                ],
            ),
            (
                "missing_rank.jsonl",
                [
                    _rec(day=0, rank=1, anom=10.0, t_offset=10),
                    _rec(day=0, rank=3, anom=9.0, t_offset=20),
                ],
            ),
            (
                "non_one_start_rank.jsonl",
                [
                    _rec(day=0, rank=2, anom=10.0, t_offset=10),
                    _rec(day=0, rank=3, anom=9.0, t_offset=20),
                ],
            ),
            (
                "wrong_score_order.jsonl",
                [
                    _rec(day=0, rank=1, anom=1.0, t_offset=10),
                    _rec(day=0, rank=2, anom=5.0, t_offset=20),
                ],
            ),
            (
                "wrong_tiebreak_time.jsonl",
                [
                    _rec(day=0, rank=1, anom=5.0, t_offset=30, user="U1@DOM1"),
                    _rec(day=0, rank=2, anom=5.0, t_offset=10, user="U1@DOM1"),
                ],
            ),
            (
                "wrong_tiebreak_user.jsonl",
                [
                    _rec(day=0, rank=1, anom=5.0, t_offset=10, user="U_B@DOM1"),
                    _rec(day=0, rank=2, anom=5.0, t_offset=10, user="U_A@DOM1"),
                ],
            ),
        ]

        for fname, bad_rows in invalid_cases:
            bad_p = _write_jsonl(fname, bad_rows)
            assert main(["alerts", "--input", str(bad_p)]) == EXIT_INTEGRITY, fname
            _ = capsys.readouterr()
            assert main(["status", "--alerts-jsonl", str(bad_p)]) == EXIT_INTEGRITY, fname
            _ = capsys.readouterr()

        # Also verify status --run-dir rejects corrupted alert file inside run_dir
        bad_run_dir = tmp_path / "bad_run_dir"
        bad_run_dir.mkdir()
        (bad_run_dir / "alerts_top100.jsonl").write_text(
            _write_jsonl("tmp_bad.jsonl", invalid_cases[0][1]).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        assert main(["status", "--run-dir", str(bad_run_dir)]) == EXIT_INTEGRITY
        _ = capsys.readouterr()

    def test_alerts_and_status_reject_test_period_alerts_and_check_stream_seq(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def _row(
            *,
            t_val: int,
            rank: int,
            anom: float = 5.0,
            stream_seq: int = 1,
        ) -> dict[str, Any]:
            day = t_val // 86400
            return {
                "time": t_val,
                "day_index": day,
                "split": "VAL" if day >= 8 else "TRAIN",
                "src_user": "U1@DOM1",
                "dst_user": "U1@DOM1",
                "src_computer": "C1",
                "dst_computer": "C2",
                "auth_type": "Kerberos",
                "logon_type": "Network",
                "orientation": "LogOn",
                "result": "Success",
                "modality_mask": [1, 0, 0],
                "event_id": f"HeteroGraphSAGE_{t_val}_U1@DOM1_C1_C2",
                "stream_seq": stream_seq,
                "line_no": stream_seq,
                "model_name": "HeteroGraphSAGE",
                "model_architecture": "graphsage",
                "checkpoint_path": "ckpt.pt",
                "checkpoint_sha256": "abc",
                "checkpoint_schema_version": "1.4",
                "checkpoint_epoch": 1,
                "compatibility_score": -anom,
                "anomaly_score": anom,
                "score_direction": "higher_is_more_anomalous",
                "rank": rank,
                "in_budgets": [50, 100, 500, 1000],
            }

        def _write(name: str, rows: list[dict[str, Any]]) -> Path:
            p = tmp_path / name
            p.write_text(
                "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n",
                encoding="utf-8",
            )
            return p

        # 1. Normal pre-Test alert JSONL (including 1036799 = TEST_START_TIME - 1) is accepted
        pre_p = _write("pre_test.jsonl", [_row(t_val=100, rank=1), _row(t_val=1036799, rank=1)])
        assert main(["alerts", "--input", str(pre_p)]) == EXIT_OK
        _ = capsys.readouterr()
        assert main(["status", "--alerts-jsonl", str(pre_p)]) == EXIT_OK
        _ = capsys.readouterr()

        # 2. Test-period alert (1050000 in [1036800, 1296000)) rejected with exit 5 without export
        test_mid_rows = [_row(t_val=100, rank=1), _row(t_val=1050000, rank=1)]
        test_mid_p = _write("test_mid.jsonl", test_mid_rows)
        src_bytes = test_mid_p.read_bytes()
        blocked_export = tmp_path / "should_not_exist.jsonl"
        assert (
            main(["alerts", "--input", str(test_mid_p), "--export", str(blocked_export)])
            == EXIT_TEST_BOUNDARY
        )
        _ = capsys.readouterr()
        assert not blocked_export.exists()
        assert test_mid_p.read_bytes() == src_bytes
        assert main(["status", "--alerts-jsonl", str(test_mid_p)]) == EXIT_TEST_BOUNDARY
        _ = capsys.readouterr()

        # 3. Test-period alert inside run_dir rejected with exit 5 by status --run-dir
        test_run_dir = tmp_path / "test_run_dir"
        test_run_dir.mkdir()
        (test_run_dir / "alerts_top100.jsonl").write_bytes(src_bytes)
        assert main(["status", "--run-dir", str(test_run_dir)]) == EXIT_TEST_BOUNDARY
        _ = capsys.readouterr()

        # 4. Exact TEST_START_TIME (1036800) rejected with exit 5; TEST_END_TIME (1296000) accepted
        at_start_p = _write("at_test_start.jsonl", [_row(t_val=1036800, rank=1)])
        assert main(["alerts", "--input", str(at_start_p)]) == EXIT_TEST_BOUNDARY
        _ = capsys.readouterr()
        assert main(["status", "--alerts-jsonl", str(at_start_p)]) == EXIT_TEST_BOUNDARY
        _ = capsys.readouterr()

        at_end_p = _write("at_test_end.jsonl", [_row(t_val=1296000, rank=1)])
        assert main(["alerts", "--input", str(at_end_p)]) == EXIT_OK
        _ = capsys.readouterr()
        assert main(["status", "--alerts-jsonl", str(at_end_p)]) == EXIT_OK
        _ = capsys.readouterr()

        # 5. Equal 6-field keys check stream_seq ascending tie-order
        seq_ok_p = _write(
            "seq_ok.jsonl",
            [
                _row(t_val=200, rank=1, anom=5.0, stream_seq=2),
                _row(t_val=200, rank=2, anom=5.0, stream_seq=5),
            ],
        )
        assert main(["alerts", "--input", str(seq_ok_p)]) == EXIT_OK
        _ = capsys.readouterr()
        assert main(["status", "--alerts-jsonl", str(seq_ok_p)]) == EXIT_OK
        _ = capsys.readouterr()

        seq_bad_p = _write(
            "seq_bad.jsonl",
            [
                _row(t_val=200, rank=1, anom=5.0, stream_seq=5),
                _row(t_val=200, rank=2, anom=5.0, stream_seq=2),
            ],
        )
        assert main(["alerts", "--input", str(seq_bad_p)]) == EXIT_INTEGRITY
        _ = capsys.readouterr()
        assert main(["status", "--alerts-jsonl", str(seq_bad_p)]) == EXIT_INTEGRITY
        _ = capsys.readouterr()


def test_explain_cli_help_end_to_end_overwrite_cuda_and_test_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify explain --help, GAT explain flow, overwrite guard, CUDA fail, & Test block."""
    assert main(["explain", "--help"]) == EXIT_OK
    help_out = capsys.readouterr().out
    assert "--alerts-jsonl" in help_out
    assert "--output-json" in help_out

    ckpt_path, std_path = _make_synthetic_checkpoint(tmp_path, arch="gat")
    assert std_path is not None

    raw_auth = tmp_path / "synth_auth.txt"
    raw_auth.write_text(
        "\n".join(
            [
                _format_lanl_line(_ev(0, "U0@DOM1", "C0", "C1")),
                _format_lanl_line(_ev(100, "U1@DOM1", "C1", "C2")),
                _format_lanl_line(_ev(150, "U1@DOM1", "C2", "C3")),
                _format_lanl_line(_ev(200, "U1@DOM1", "C1", "C3")),
                _format_lanl_line(_ev(200, "U2@DOM1", "C4", "C5")),
                _format_lanl_line(_ev(300, "U1@DOM1", "C3", "C6")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    alerts_path = tmp_path / "alerts.jsonl"
    metrics_path = tmp_path / "metrics.json"
    rc_score = main(
        [
            "score",
            "--checkpoint",
            str(ckpt_path),
            "--standardizer-path",
            str(std_path),
            "--input",
            str(raw_auth),
            "--device",
            "cpu",
            "--output-jsonl",
            str(alerts_path),
            "--output-metrics",
            str(metrics_path),
        ]
    )
    assert rc_score == EXIT_OK
    _ = capsys.readouterr()

    out_json = tmp_path / "explanations.json"
    out_jsonl = tmp_path / "explanations.jsonl"
    rc_exp = main(
        [
            "--format",
            "json",
            "explain",
            "--alerts-jsonl",
            str(alerts_path),
            "--input",
            str(raw_auth),
            "--checkpoint",
            str(ckpt_path),
            "--standardizer-path",
            str(std_path),
            "--device",
            "cpu",
            "--seed",
            "42",
            "--exact-sampling-context",
            "--output-json",
            str(out_json),
            "--output-jsonl",
            str(out_jsonl),
        ]
    )
    assert rc_exp == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["explanation_count"] == 6
    # Raw stream starts at t=0 without a manifest -> coverage_assumed, never complete.
    assert payload["replay_provenance"]["coverage_verification_state"] == "coverage_assumed"
    assert (
        payload["replay_provenance"]["history_completeness_status"]
        == "assumed_complete_unverified_source"
    )
    assert len(payload["attack_chains"]) >= 1
    assert payload["attack_chains"][0]["confirmation_status"] == "correlative_candidate_only"
    assert payload["attack_chains"][0]["is_confirmed_lateral_movement"] is False

    # Same-timestamp t=200 explanations both see ONLY t<200 (never t=200 siblings).
    t200_exps = [exp for exp in payload["explanations"] if exp["event"]["time"] == 200]
    assert len(t200_exps) == 2
    warm_t200 = [exp for exp in t200_exps if exp["attention_evidence"]["available"]]
    assert len(warm_t200) == 1
    assert warm_t200[0]["attention_evidence"]["score_invariance_verified"] is True
    for exp in t200_exps:
        assert all(
            edge["last_seen"] < 200.0 for edge in exp["causal_graph_context"]["subgraph"]["edges"]
        )
        # Even with --exact-sampling-context, CLI must NOT report original parity as verified.
        assert exp["model_prediction"]["recomputed_score_parity_status"] == "not_verified"
        assert exp["model_prediction"]["recomputed_score_verified"] is False

    # Verified binary train manifest -> coverage_verified & complete_up_to_alert_boundary.
    cache_dir = tmp_path / "cli_cache"
    build_d4_event_shards(raw_auth, cache_dir, verify_source=False)
    assert (
        main(
            [
                "--format",
                "json",
                "explain",
                "--alerts-jsonl",
                str(alerts_path),
                "--stream-cache-dir",
                str(cache_dir),
                "--split",
                "train",
            ]
        )
        == EXIT_OK
    )
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["replay_provenance"]["coverage_verification_state"] == "coverage_verified"
    assert (
        ver_payload["replay_provenance"]["history_completeness_status"]
        == "complete_up_to_alert_boundary"
    )

    # Replay without initial state beginning after t=0 must mark incomplete in event & bundle.
    gap_raw = tmp_path / "gap_auth.txt"
    gap_raw.write_text(
        "\n".join(
            [
                _format_lanl_line(_ev(100, "U1@DOM1", "C1", "C2")),
                _format_lanl_line(_ev(300, "U1@DOM1", "C3", "C6")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--format",
                "json",
                "explain",
                "--alerts-jsonl",
                str(alerts_path),
                "--day",
                "0",
                "--k",
                "50",
                "--input",
                str(gap_raw),
            ]
        )
        == EXIT_OK
    )
    gap_payload = json.loads(capsys.readouterr().out)
    assert gap_payload["replay_provenance"]["coverage_verification_state"] == "coverage_incomplete"
    assert (
        gap_payload["replay_provenance"]["history_completeness_status"]
        == "incomplete_unverified_prefix_gap"
    )
    assert all(
        e["replay_provenance"]["coverage_verification_state"] == "coverage_incomplete"
        and e["replay_provenance"]["history_completeness_status"]
        == "incomplete_unverified_prefix_gap"
        for e in gap_payload["explanations"]
    )

    # Output overwrite protection refuses without --overwrite before writing.
    before_bytes = out_json.read_bytes()
    assert (
        main(
            [
                "explain",
                "--alerts-jsonl",
                str(alerts_path),
                "--output-json",
                str(out_json),
            ]
        )
        == EXIT_USAGE
    )
    _ = capsys.readouterr()
    assert out_json.read_bytes() == before_bytes

    # Unavailable --device cuda exits with EXIT_DEVICE (6).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert (
        main(
            [
                "explain",
                "--alerts-jsonl",
                str(alerts_path),
                "--checkpoint",
                str(ckpt_path),
                "--standardizer-path",
                str(std_path),
                "--device",
                "cuda",
            ]
        )
        == EXIT_DEVICE
    )
    _ = capsys.readouterr()

    # Test split, Test replay window, and Test alerts are rejected with EXIT_TEST_BOUNDARY (5).
    assert (
        main(["explain", "--alerts-jsonl", str(alerts_path), "--split", "test"])
        == EXIT_TEST_BOUNDARY
    )
    _ = capsys.readouterr()
    assert (
        main(
            [
                "explain",
                "--alerts-jsonl",
                str(alerts_path),
                "--input",
                str(raw_auth),
                "--max-time",
                "1036805",
            ]
        )
        == EXIT_TEST_BOUNDARY
    )
    _ = capsys.readouterr()

    test_alerts = tmp_path / "test_alerts.jsonl"
    test_row = json.loads(alerts_path.read_text(encoding="utf-8").splitlines()[0])
    test_row["time"] = 1_036_800
    test_row["day_index"] = 12
    test_row["rank"] = 1
    test_alerts.write_text(json.dumps(test_row) + "\n", encoding="utf-8")
    assert main(["explain", "--alerts-jsonl", str(test_alerts)]) == EXIT_TEST_BOUNDARY
    _ = capsys.readouterr()


def test_dashboard_cli_check_only_errors_and_live_subprocess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import urllib.request

    assert main(["dashboard", "--help"]) == EXIT_OK
    _ = capsys.readouterr()

    # Empty standby check-only succeeds cleanly
    assert main(["--format", "json", "dashboard", "--check-only"]) == EXIT_OK
    empty_out = json.loads(capsys.readouterr().out)
    assert empty_out["command"] == "dashboard"
    assert empty_out["is_empty"] is True
    assert empty_out["mode"] == "empty_state"
    assert empty_out["read_only"] is True
    assert empty_out["labels_used"] is False
    assert empty_out["test_partition_protected"] is True

    # Non-loopback host rejected unless --allow-nonlocal-bind is passed
    assert (
        main(["dashboard", "--host", "0.0.0.0", "--check-only"])
        == EXIT_USAGE
    )
    _ = capsys.readouterr()
    assert (
        main(
            [
                "--format",
                "json",
                "dashboard",
                "--host",
                "0.0.0.0",
                "--allow-nonlocal-bind",
                "--check-only",
            ]
        )
        == EXIT_OK
    )
    _ = capsys.readouterr()

    # Explicit missing, malformed, and Test-period files map cleanly to CLI exit codes
    assert (
        main(
            [
                "dashboard",
                "--alerts-jsonl",
                str(tmp_path / "missing.jsonl"),
                "--check-only",
            ]
        )
        == EXIT_NOT_FOUND
    )
    _ = capsys.readouterr()

    bad_json = tmp_path / "malformed.jsonl"
    bad_json.write_text("{bad json\n", encoding="utf-8")
    assert main(["dashboard", "--alerts-jsonl", str(bad_json), "--check-only"]) == EXIT_INTEGRITY
    _ = capsys.readouterr()

    alerts_path = tmp_path / "alerts_top1000.jsonl"
    valid_rec = {
        "time": 120,
        "day_index": 0,
        "split": "train",
        "src_user": "U1@DOM1",
        "dst_user": "U1@DOM1",
        "src_computer": "C1",
        "dst_computer": "C2",
        "auth_type": "Kerberos",
        "logon_type": "Network",
        "orientation": "LogOn",
        "result": "Success",
        "modality_mask": [1, 1, 1],
        "event_id": "ev-dash-1",
        "stream_seq": 0,
        "line_no": 1,
        "model_name": "HeteroGAT",
        "model_architecture": "gat",
        "checkpoint_path": "local/ckpt.pt",
        "checkpoint_sha256": "b" * 64,
        "checkpoint_schema_version": "1.4",
        "checkpoint_epoch": 2,
        "compatibility_score": -2.25,
        "anomaly_score": 2.25,
        "score_direction": "higher_is_more_anomalous",
        "is_cold_start_user": True,
        "is_cold_start_src_host": False,
        "is_cold_start_dst_host": False,
        "rank": 1,
        "in_budgets": [50, 100, 500, 1000],
    }
    alerts_path.write_text(json.dumps(valid_rec) + "\n", encoding="utf-8")

    test_alerts = tmp_path / "test_alerts.jsonl"
    t_rec = dict(valid_rec)
    t_rec["time"] = 1_036_800
    t_rec["day_index"] = 12
    test_alerts.write_text(json.dumps(t_rec) + "\n", encoding="utf-8")
    assert (
        main(["dashboard", "--alerts-jsonl", str(test_alerts), "--check-only"])
        == EXIT_TEST_BOUNDARY
    )
    _ = capsys.readouterr()

    # Check-only with --run-dir succeeds
    assert (
        main(["--format", "json", "dashboard", "--run-dir", str(tmp_path), "--check-only"])
        == EXIT_OK
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["total_alerts"] == 1
    assert run_out["mode"] == "alerts_only"

    # Real subprocess run over localhost with ephemeral port
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "graphsentinel",
            "--format",
            "json",
            "dashboard",
            "--run-dir",
            str(tmp_path),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        lines: list[str] = []
        startup_json: dict[str, Any] | None = None
        for line in proc.stdout:
            lines.append(line)
            if line.rstrip("\r\n") == "}":
                startup_json = json.loads("".join(lines))
                break
        assert startup_json is not None
        url = str(startup_json["url"])
        with urllib.request.urlopen(f"{url}/", timeout=5.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Security Overview" in html
            assert "ev-dash-1" in html
        with urllib.request.urlopen(f"{url}/alerts?search=U1", timeout=5.0) as resp:
            assert resp.status == 200
            assert "Alert Explorer" in resp.read().decode("utf-8")
        with urllib.request.urlopen(
            f"{url}/alerts/detail?event_id=ev-dash-1&stream_seq=0", timeout=5.0
        ) as resp:
            assert resp.status == 200
            assert "Alert Investigation" in resp.read().decode("utf-8")
        for m2_route in ("/chains", "/mitre", "/provenance"):
            with urllib.request.urlopen(f"{url}{m2_route}", timeout=5.0) as resp:
                assert resp.status == 200
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


def test_dashboard_cli_open_browser_check_only_and_headless_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import graphsentinel.cli as cli_mod

    opened_urls: list[str] = []

    def _fake_open_raise(url: str, new: int = 0) -> bool:
        opened_urls.append(url)
        raise RuntimeError("No display / headless")

    monkeypatch.setattr(cli_mod.webbrowser, "open", _fake_open_raise)

    # Default parser flag: open_browser defaults to False
    parsed_default = cli_mod.build_parser().parse_args(["dashboard"])
    assert parsed_default.open_browser is False

    # --open-browser must be ignored under --check-only
    assert (
        main(
            [
                "dashboard",
                "--run-dir",
                str(tmp_path),
                "--check-only",
                "--open-browser",
            ]
        )
        == EXIT_OK
    )
    _ = capsys.readouterr()
    assert opened_urls == []

    # In serve mode with --open-browser on headless hosts, browser failure keeps EXIT_OK
    from graphsentinel.dashboard import DashboardServer

    monkeypatch.setattr(
        DashboardServer,
        "serve_forever",
        lambda self: None,
    )
    rc = main(
        [
            "dashboard",
            "--run-dir",
            str(tmp_path),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--open-browser",
        ]
    )
    assert rc == EXIT_OK
    out = capsys.readouterr().out
    assert "GraphSentinel Analyst Dashboard (Phase 7.4)" in out
    assert len(opened_urls) == 1
    assert "Headless/browser open skipped" in out


def test_cli_lazy_imports_and_scoped_warning_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI startup stays free of PyG and suppresses only torch.jit._script FutureWarning."""
    import graphsentinel.cli as cli_mod

    # 1. Importing graphsentinel.cli in a clean Python process must not import torch_geometric
    #    and must emit zero FutureWarnings on --help.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, graphsentinel.cli as cli; "
                "assert 'torch_geometric' not in sys.modules; "
                "rc = cli.main(['--help']); "
                "assert rc == 0; "
                "assert 'torch_geometric' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FutureWarning" not in proc.stderr
    assert "usage: graphsentinel" in proc.stdout

    # 2. Alerts inspection must also avoid importing torch_geometric.
    alerts_file = tmp_path / "alerts.jsonl"
    alerts_file.write_text("", encoding="utf-8")
    proc_alerts = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, graphsentinel.cli as cli; "
                f"rc = cli.main(['--format', 'json', 'alerts', '--input', {str(alerts_file)!r}]); "
                "assert rc == 0; "
                "assert 'torch_geometric' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_alerts.returncode == 0, proc_alerts.stderr
    assert "torch.jit.script" not in proc_alerts.stderr

    # 3. Dashboard --check-only invokes PyG transitively inside main() cleanly with zero
    #    torch.jit.script FutureWarning noise on stderr.
    proc_dash = subprocess.run(
        [sys.executable, "-m", "graphsentinel", "--format", "json", "dashboard", "--check-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dash.returncode == 0, proc_dash.stderr
    assert "torch.jit.script" not in proc_dash.stderr

    # 4. Unrelated FutureWarnings inside CLI handlers must remain completely visible.
    import warnings

    def _emit_unrelated_future_warning(args: object, fmt: str) -> int:
        warnings.warn("synthetic_unrelated_future_warning", FutureWarning, stacklevel=1)
        return EXIT_OK

    monkeypatch.setattr(cli_mod, "_cmd_alerts", _emit_unrelated_future_warning)
    with pytest.warns(FutureWarning, match="synthetic_unrelated_future_warning"):
        assert cli_mod.main(["alerts", "--input", str(alerts_file)]) == EXIT_OK
    _ = capsys.readouterr()







