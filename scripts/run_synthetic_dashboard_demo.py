"""Synthetic pre-Test end-to-end demonstration for the Phase 7.4 Analyst Dashboard.

Generates synthetic pre-Test LANL-format authentication telemetry (``SYNTH_*``,
strictly ``0 <= t < TEST_START_TIME``) and executes the unmodified Phase 7.1
``TemporalInferenceEngine`` and Phase 7.3 ``AlertExplainer`` using an existing
trained checkpoint without modifying frozen modules, fabricating checkpoints,
ingesting Red Team labels, or evaluating Validation/Test performance.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from graphsentinel.dashboard import DashboardServer, load_dashboard_store
from graphsentinel.detection.inference import CheckpointPredictor, TemporalInferenceEngine
from graphsentinel.explainability.explainer import AlertExplainer
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import TEST_START_TIME
from graphsentinel.utils.provenance import utc_now_iso

DEFAULT_CHECKPOINT_PATH = Path(
    "local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt"
)
DEFAULT_STANDARDIZER_PATH = Path("models/edge_standardizer.pt")
DEFAULT_DEMO_OUTPUT_DIR = Path("local/demo/phase7_4_synthetic_demo")


def build_synthetic_pretest_events() -> tuple[AuthEvent, ...]:
    """Return a bounded, chronological synthetic pre-Test authentication stream."""
    events = (
        AuthEvent(
            time=100,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C1",
            dst_computer="SYNTH_C2",
            auth_type="Kerberos",
            logon_type="Interactive",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=150,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C2",
            dst_computer="SYNTH_C3",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=220,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C1",
            dst_computer="SYNTH_C2",
            auth_type="Kerberos",
            logon_type="Interactive",
            orientation="LogOff",
            result="Success",
        ),
        AuthEvent(
            time=300,
            src_user="SYNTH_U2@SYNTH.DOM",
            dst_user="SYNTH_U2@SYNTH.DOM",
            src_computer="SYNTH_C4",
            dst_computer="SYNTH_C2",
            auth_type="NTLM",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=420,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C2",
            dst_computer="SYNTH_C5",
            auth_type="Kerberos",
            logon_type="RemoteInteractive",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=540,
            src_user="SYNTH_U3@SYNTH.DOM",
            dst_user="SYNTH_U3@SYNTH.DOM",
            src_computer="SYNTH_C5",
            dst_computer="SYNTH_C6",
            auth_type="?",
            logon_type="?",
            orientation="LogOn",
            result="Success",
        ),
        # Day 1 synthetic pre-Test events (strictly below TRAIN_END_TIME < TEST_START_TIME)
        AuthEvent(
            time=86500,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C5",
            dst_computer="SYNTH_C7",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=86800,
            src_user="SYNTH_U4@SYNTH.DOM",
            dst_user="SYNTH_U4@SYNTH.DOM",
            src_computer="SYNTH_C7",
            dst_computer="SYNTH_C8",
            auth_type="Kerberos",
            logon_type="RemoteInteractive",
            orientation="LogOn",
            result="Success",
        ),
        AuthEvent(
            time=87100,
            src_user="SYNTH_U1@SYNTH.DOM",
            dst_user="SYNTH_U1@SYNTH.DOM",
            src_computer="SYNTH_C7",
            dst_computer="SYNTH_C9",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        ),
    )
    for ev in events:
        if ev.time >= TEST_START_TIME:
            raise AssertionError(
                f"Synthetic demo timestamp {ev.time} violates pre-Test boundary "
                f"< {TEST_START_TIME}."
            )
    return events


def write_synthetic_pretest_stream(output_path: Path) -> Path:
    """Serialize synthetic pre-Test authentication telemetry in standard 9-column format."""
    events = build_synthetic_pretest_events()
    lines = [
        f"{ev.time},{ev.src_user},{ev.dst_user},{ev.src_computer},{ev.dst_computer},"
        f"{ev.auth_type},{ev.logon_type},{ev.orientation},{ev.result}"
        for ev in events
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def run_synthetic_demo(
    *,
    checkpoint_path: Path,
    standardizer_path: Path | None,
    output_dir: Path,
    device: str = "cpu",
    output_k: int = 50,
    chain_window_seconds: int = 3600,
) -> dict[str, Any]:
    """Run real Phase 7.1 + Phase 7.3 pipelines on synthetic pre-Test events."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SYNTHETIC DEMONSTRATION aborted: trained checkpoint missing at '{checkpoint_path}'. "
            "Supply an existing trained checkpoint with --checkpoint (Phase 7.4 must not "
            "fabricate fake trained checkpoints or train models)."
        )
    resolved_std: Path | None = None
    if standardizer_path is not None:
        if not standardizer_path.is_file():
            raise FileNotFoundError(
                f"SYNTHETIC DEMONSTRATION aborted: standardizer not found at '{standardizer_path}'."
            )
        resolved_std = standardizer_path

    output_dir.mkdir(parents=True, exist_ok=True)
    auth_path = write_synthetic_pretest_stream(output_dir / "synthetic_auth.txt")
    alerts_path = output_dir / f"alerts_top{int(output_k)}.jsonl"
    metrics_path = output_dir / "inference_metrics.json"
    exp_json_path = output_dir / "explanations.json"
    exp_jsonl_path = output_dir / "explanations.jsonl"
    manifest_path = output_dir / "SYNTHETIC_DEMO_MANIFEST.json"

    predictor = CheckpointPredictor.from_checkpoint(
        checkpoint_path,
        standardizer_path=resolved_std,
        device=device,
        strict_d4_standardizer=True,
    )
    engine = TemporalInferenceEngine(predictor, batch_size=64, seed=42)
    run_res = engine.run(
        auth_path,
        output_jsonl_path=alerts_path,
        output_metrics_path=metrics_path,
        output_k=int(output_k),
    )

    alerts_for_explain = run_res.alerts_buffer.get_alerts(k=int(output_k))
    explainer = AlertExplainer(predictor=predictor, seed=42)
    bundle = explainer.explain(
        alerts_for_explain,
        alerts_jsonl_path=alerts_path,
        replay_source=auth_path,
        max_hops=1,
        max_subgraph_edges=40,
        chain_window_seconds=int(chain_window_seconds),
        min_chain_len=2,
    )
    bundle.export_json(exp_json_path)
    bundle.export_jsonl(exp_jsonl_path)

    store = load_dashboard_store(run_dir=output_dir)
    overview = store.get_overview()
    manifest: dict[str, Any] = {
        "notice": "SYNTHETIC DEMONSTRATION",
        "disclaimer": (
            "SYNTHETIC DEMONSTRATION ONLY: Generated from constructed pre-Test synthetic "
            "authentication records (< 1036800) using unmodified Phase 7.1/7.3 interfaces. "
            "Does not measure Recall@K, MRR, or detection accuracy."
        ),
        "generated_at_utc": utc_now_iso(),
        "labels_used": False,
        "evaluation_metrics_computed": False,
        "test_partition_protected": True,
        "checkpoint_path": str(checkpoint_path),
        "model_architecture": predictor.model_architecture,
        "output_dir": str(output_dir),
        "alerts_jsonl": str(alerts_path),
        "explanations_json": str(exp_json_path),
        "explanations_jsonl": str(exp_jsonl_path),
        "metrics_json": str(metrics_path),
        "loaded_alerts": overview.total_alerts,
        "loaded_chains": len(bundle.attack_chains),
        "consistency_status": overview.provenance.consistency_status,
        "coverage_badge": overview.provenance.coverage_badge,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the Phase 7.4 synthetic demonstration runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded SYNTHETIC DEMONSTRATION of Phase 7.1 inference, "
            "Phase 7.3 explainability, and Phase 7.4 dashboard artifact generation."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to an existing trained GraphSentinel checkpoint.",
    )
    parser.add_argument(
        "--standardizer",
        type=Path,
        default=(DEFAULT_STANDARDIZER_PATH if DEFAULT_STANDARDIZER_PATH.exists() else None),
        help="Optional fitted D4 EdgeFeatureStandardizer path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DEMO_OUTPUT_DIR,
        help="Directory to write synthetic demonstration artifacts.",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--k", type=int, default=50, choices=(50, 100, 500, 1000))
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch the read-only localhost dashboard server after generating demo artifacts.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate synthetic pre-Test artifacts and optionally serve the local dashboard."""
    args = build_arg_parser().parse_args(argv)
    try:
        manifest = run_synthetic_demo(
            checkpoint_path=args.checkpoint,
            standardizer_path=args.standardizer,
            output_dir=args.output_dir,
            device=args.device,
            output_k=args.k,
        )
    except Exception as exc:
        print(f"SYNTHETIC DEMONSTRATION Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print("=" * 72)
    print("GRAPHSENTINEL SYNTHETIC DEMONSTRATION COMPLETE")
    print("  Note: Synthetic pre-Test telemetry only; no Recall@K / MRR / Red Team labels used.")
    print(f"  Output Dir     : {manifest['output_dir']}")
    print(f"  Model Arch     : {manifest['model_architecture']}")
    print(f"  Loaded Alerts  : {manifest['loaded_alerts']}")
    print(f"  Chains Formed  : {manifest['loaded_chains']} (correlative_candidate_only)")
    print(f"  Consistency    : {manifest['consistency_status']}")
    print(f"  Coverage Badge : {manifest['coverage_badge']}")
    print(f"  Launch Command : graphsentinel dashboard --run-dir {manifest['output_dir']}")
    print("=" * 72)

    if args.serve:
        store = load_dashboard_store(run_dir=Path(manifest["output_dir"]))
        server = DashboardServer(store, host=args.host, port=int(args.port))
        print(f"Serving SYNTHETIC DEMONSTRATION dashboard at {server.url} (Ctrl+C to stop)")
        if args.open_browser:
            try:
                webbrowser.open(server.url, new=2)
            except Exception as exc:
                print(f"Browser auto-open skipped cleanly: {exc}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down synthetic demonstration dashboard.")
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
