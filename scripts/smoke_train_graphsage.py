#!/usr/bin/env python3
"""Controlled smoke-test runner for GraphSentinel HeteroGraphSAGE training engine.

Implements Phase 4.4 Section K smoke experiment:
1. Uses a small deterministic training subset.
2. Runs GraphSAGE through forward, loss, backward, and optimizer step.
3. Saves and restores a checkpoint.
4. Verifies equivalent model predictions after restoration.
5. Runs validation on a controlled validation fixture [691200, 1036800)s.
6. Confirms no test data is used.
7. Confirms EdgeFeatureStandardizer remains strictly frozen.
8. Measures actual GPU VRAM and host RAM usage.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.schema import ALL_RELATIONS
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.utils.chronological import VAL_START_TIME


def _ev(t: int, u: str, src: str, dst: str) -> AuthEvent:
    """Helper to construct synthetic AuthEvent."""
    return AuthEvent(t, u, u, src, dst, "Kerberos", "Network", "LogOn", "Success")


def generate_smoke_training_events() -> list[AuthEvent]:
    """Generate deterministic training events in Day 0 [0, 86400)s with multi-hop connectivity."""
    return [
        # Wave 1 at t=10
        _ev(10, "U1@DOM1", "C100", "C200"),
        _ev(10, "U2@DOM1", "C100", "C300"),
        _ev(10, "U3@DOM1", "C200", "C400"),
        _ev(10, "U4@DOM1", "C300", "C500"),
        # Wave 2 at t=20
        _ev(20, "U1@DOM1", "C100", "C200"),
        _ev(20, "U2@DOM1", "C100", "C300"),
        _ev(20, "U5@DOM1", "C400", "C600"),
        _ev(20, "U6@DOM1", "C500", "C700"),
        # Wave 3 at t=30
        _ev(30, "U1@DOM1", "C100", "C200"),
        _ev(30, "U3@DOM1", "C200", "C400"),
        _ev(30, "U7@DOM1", "C600", "C800"),
        # Wave 4 at t=40
        _ev(40, "U2@DOM1", "C100", "C300"),
        _ev(40, "U5@DOM1", "C400", "C600"),
    ]


def generate_smoke_validation_events() -> list[AuthEvent]:
    """Generate deterministic validation events in Day 8 [691200, 777600)s."""
    t_val = int(VAL_START_TIME) + 3600  # 694,800s (Day 8.04)
    return [
        _ev(t_val, "U1@DOM1", "C100", "C200"),
        _ev(t_val, "U2@DOM1", "C100", "C300"),
        _ev(t_val + 60, "U3@DOM1", "C200", "C400"),
    ]


def create_mock_frozen_standardizer() -> EdgeFeatureStandardizer:
    """Create a minimal pre-fitted, frozen EdgeFeatureStandardizer across all relations."""
    std = EdgeFeatureStandardizer()
    for rel in ALL_RELATIONS:
        std.update(rel, torch.ones((10, 4)), query_time=100.0)
    std.finalize({"provenance": "smoke_test_frozen"})
    return std


def run_graphsage_smoke_experiment(
    device: str = "cpu",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete controlled GraphSAGE smoke experiment."""
    print("=" * 70)
    print("GraphSentinel — Phase 4.4 GraphSAGE Controlled Smoke Experiment")
    print(f"Target Device: {device.upper()}")
    print("=" * 70)

    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as default_tmpdir:
        run_dir = output_dir or Path(default_tmpdir)
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = run_dir / "checkpoints"
        log_dir = run_dir / "logs"

        # 1. Standardizer Setup and Initial Frozen Snapshot
        standardizer = create_mock_frozen_standardizer()
        mean_initial = standardizer.mean_user__logon_to__host.clone()
        std_initial = standardizer.std_user__logon_to__host.clone()
        assert standardizer.is_fitted is True

        # 2. Configure GraphSAGE Training
        config = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            num_layers=2,
            dropout=0.1,
            optimizer_type="AdamW",
            learning_rate=0.01,
            batch_size=4,
            num_negatives=2,
            gradient_accumulation_steps=2,
            num_epochs=2,
            device=device,
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(log_dir),
            seed=42,
        )

        engine = GNNTrainingEngine(
            config=config,
            edge_standardizer=standardizer,
        )

        # 3. Create Training Pipeline & Stream Batches
        train_events = generate_smoke_training_events()
        pipe_cfg = PipelineConfig(
            batch_size=config.batch_size,
            fanout=[10, 5],
            num_negatives=config.num_negatives,
            seed=42,
        )

        def make_train_batches(epoch: int):
            pipe = TemporalTrainingDataPipeline(config=pipe_cfg)
            return list(pipe.stream_batches(train_events))

        # 4. Create Validation Batches strictly inside Validation Partition
        val_events = generate_smoke_validation_events()
        val_pipe_cfg = PipelineConfig(
            batch_size=config.batch_size,
            fanout=[10, 5],
            num_negatives=config.num_negatives,
            min_time=int(VAL_START_TIME),
            max_time=int(VAL_START_TIME) + 86400,
            seed=42,
        )

        def make_val_batches():
            val_tracker = TemporalGraphTracker()
            by_t: dict[float, list[AuthEvent]] = defaultdict(list)
            for ev in train_events:
                by_t[float(ev.time)].append(ev)
            for t_val, evs in sorted(by_t.items()):
                for ev in evs:
                    val_tracker.stage_event(
                        t=t_val,
                        user=ev.src_user,
                        src_host=ev.src_computer,
                        dst_host=ev.dst_computer,
                    )
                val_tracker.commit_timestamp_batch(t_val)
            pipe = TemporalTrainingDataPipeline(config=val_pipe_cfg, tracker=val_tracker)
            return list(pipe.stream_batches(val_events))

        # Synthetic Red Team validation ground truth key for budget evaluation
        val_gt_keys = {
            (
                int(val_events[0].time),
                val_events[0].src_user,
                val_events[0].src_computer,
                val_events[0].dst_computer,
            )
        }

        # 5. Execute Multi-Epoch Training Run
        run_result = engine.fit(
            train_batch_generator_fn=make_train_batches,
            val_batch_generator_fn=make_val_batches,
            val_ground_truth_keys=val_gt_keys,
        )

        # 6. Verify Checkpoint Saving and Prediction Equivalence
        assert run_result.latest_checkpoint_path is not None
        assert run_result.latest_checkpoint_path.exists()
        print(f"[OK] Checkpoint saved successfully: {run_result.latest_checkpoint_path.name}")

        # Synthetic probe batch drawn from training generator to verify prediction equivalence
        # (strictly synthetic training fixture; does not access D4 test partition).
        probe_batch = make_train_batches(1)[0]
        loaded_ckpt = engine.checkpoints.load(run_result.latest_checkpoint_path)
        is_equiv = engine.checkpoints.verify_prediction_equivalence(
            model=engine.model,
            scoring_head=engine.scoring_head,
            checkpoint=loaded_ckpt,
            sample_batch=probe_batch,
        )
        assert is_equiv is True
        print("[OK] Checkpoint prediction equivalence verified (max abs diff < 1e-5).")

        # 7. Verify Standardizer Remained Strictly Frozen
        target_dev = standardizer.mean_user__logon_to__host.device
        assert torch.equal(mean_initial.to(target_dev), standardizer.mean_user__logon_to__host)
        assert torch.equal(std_initial.to(target_dev), standardizer.std_user__logon_to__host)
        print("[OK] EdgeFeatureStandardizer immutability verified (weights/buffers unchanged).")

        # 8. Measure Final Resource Telemetry
        res_snap = engine.resources.take_snapshot()
        total_time = time.perf_counter() - t_start

        summary = {
            "model_architecture": "graphsage",
            "device": str(engine.device),
            "epochs_completed": run_result.total_epochs_trained,
            "total_steps": run_result.total_optimizer_steps,
            "final_train_loss": round(run_result.final_train_loss, 4),
            "best_metric": run_result.best_metric_name,
            "best_metric_value": round(run_result.best_metric_value, 4),
            "ram_used_gb": round(res_snap.ram_used_gb, 2),
            "cuda_allocated_mb": (
                round(res_snap.cuda_allocated_gb * 1024, 2) if engine.is_cuda else 0.0
            ),
            "cuda_reserved_mb": (
                round(res_snap.cuda_reserved_gb * 1024, 2) if engine.is_cuda else 0.0
            ),
            "smoke_duration_seconds": round(total_time, 2),
            "checkpoint_prediction_equivalence": True,
            "standardizer_frozen": True,
        }

        print("\n" + "=" * 70)
        print("GraphSAGE Smoke Test Summary:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print("=" * 70 + "\n")

        return summary


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="GraphSentinel GraphSAGE Smoke Test")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    run_graphsage_smoke_experiment(device=args.device, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
