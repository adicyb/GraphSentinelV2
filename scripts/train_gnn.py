#!/usr/bin/env python3
"""Production CLI entrypoint for GraphSentinel GNN training under Decisions A10 and D4.

Features:
- Wires configs/graphsage_train.yaml or configs/gat_train.yaml (and CLI overrides).
- Enforces frozen training-fitted EdgeFeatureStandardizer (never fits on Val/Test).
- Uses compact incremental TemporalGraphTracker + recursive midpoint sub-batch splitting
  with zero silent neighbor truncation.
- Computes accurate CosineAnnealingLR total_steps horizon.
- Saves v1.4 checkpoints capturing model, optimizer, scheduler, scaler, and sampler RNGs.
- Selects best checkpoint strictly on D4 Validation Recall@100 (cold-start complete,
  zero candidate drops) using Validation Red Team keys [691200, 1036800) only.
- Completely quarantines the held-out Test partition [1036800, 1296000).
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from graphsentinel.evaluation.redteam_inspection import dedupe_rows, read_redteam
from graphsentinel.evaluation.streaming_eval import validate_spill_directory
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.negative_sampler import CorruptionMode, NegativeSamplingStrategy
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.training.checkpoint import atomic_torch_save
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import BinaryEventBatchIterator
from graphsentinel.training.validator import ValidationResult
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    TRAIN_END_TIME,
    TRAIN_START_TIME,
    VAL_END_TIME,
    VAL_START_TIME,
)
from graphsentinel.utils.provenance import (
    collect_resource_telemetry,
    collect_software_versions,
    compute_file_sha256,
    utc_now_iso,
    write_json_atomic,
)


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train GraphSentinel HeteroGraphSAGE/GAT under frozen A10/D4 protocol.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML TrainingConfig.")
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to raw LANL auth.txt / auth.txt.gz.",
    )
    parser.add_argument(
        "--redteam-path",
        type=Path,
        default=Path("data/raw/lanl/redteam.txt.gz"),
        help="Path to Red Team ground truth (filtered to Validation [691200, 1036800) only).",
    )
    parser.add_argument(
        "--stream-cache-dir",
        type=Path,
        default=None,
        help="Optional pre-built binary LogOn shard directory (cache/gnn_streams).",
    )
    parser.add_argument(
        "--standardizer-path",
        type=Path,
        default=None,
        help="Override path to frozen training-fitted EdgeFeatureStandardizer.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique run directory identifier (default: timestamped UTC run ID).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base experiment directory (unique run subdir created inside unless exact).",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Override device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=(
            "Override num_epochs (changes total LR horizon; prefer --stop-after-epoch "
            "for gated runs)."
        ),
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help=(
            "Stop cleanly after completing this epoch number without altering config.num_epochs "
            "or the total_optimizer_steps cosine LR horizon."
        ),
    )
    parser.add_argument(
        "--max-train-events",
        type=int,
        default=None,
        help="Optional bounded ceiling on training LOGON events.",
    )
    parser.add_argument(
        "--max-val-events",
        type=int,
        default=None,
        help="Optional bounded ceiling on validation LOGON events.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Path to v1.0-v1.4 checkpoint for resumption.",
    )
    parser.add_argument(
        "--save-train-end-state",
        type=Path,
        default=None,
        help="Optional path to persist compact post-Train [0, 691200) graph tracker state.",
    )
    parser.add_argument(
        "--eval-temp-dir",
        type=Path,
        default=None,
        help=(
            "Explicit NVMe/disk-backed directory for Validation spill files "
            "(default: <run_dir>/eval_spill)."
        ),
    )
    return parser.parse_args()


def load_validation_only_keys(redteam_path: Path) -> set[tuple[int, str, str, str]]:
    """Load unique Red Team compromise keys strictly restricted to Validation [691200, 1036800).

    Strictly discards any Training or held-out Test keys to guarantee complete Test isolation.
    """
    raw_rows, _ = read_redteam(redteam_path)
    unique_rows, _ = dedupe_rows(raw_rows)
    return {
        (r.time, r.user, r.src, r.dst)
        for r in unique_rows
        if VAL_START_TIME <= r.time < VAL_END_TIME
    }


def _load_verified_standardizer(path: Path) -> EdgeFeatureStandardizer:
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen EdgeFeatureStandardizer artifact not found at '{path}'. "
            "Run scripts/fit_edge_standardizer.py on [0, 691200) first."
        )
    std = EdgeFeatureStandardizer.load(path)
    if not std.is_fitted:
        raise ValueError(f"Loaded standardizer at '{path}' is not fitted.")
    if float(std.train_end_time) != float(TRAIN_END_TIME):
        raise ValueError(
            f"Standardizer train_end_time={std.train_end_time} != frozen D4 {TRAIN_END_TIME}."
        )
    std.eval()
    return std


def _count_timestamp_batches(
    source: Path | BinaryEventBatchIterator,
    min_time: int,
    max_time: int,
    batch_size: int,
    max_events: int | None = None,
) -> int:
    if isinstance(source, BinaryEventBatchIterator):
        return sum(
            1 for _ in source.iter_vectorized_timestamp_slices(max_batch_size=batch_size)
        )
    it = ChronologicalEventIterator(
        source=source,
        min_time=min_time,
        max_time=max_time,
        enforce_chronological=True,
        max_events=max_events,
    )
    return sum(1 for _ in it.iter_timestamp_batches(max_batch_size=batch_size))


def main() -> int:
    """Execute GraphSentinel GNN training pipeline."""
    args = parse_args()
    cfg = TrainingConfig.from_yaml(args.config)

    # Apply explicit CLI overrides
    if args.standardizer_path is not None:
        cfg.standardizer_path = str(args.standardizer_path)
    if args.stream_cache_dir is not None:
        cfg.stream_cache_dir = str(args.stream_cache_dir)
    if args.device is not None:
        cfg.device = args.device
    if args.epochs is not None:
        cfg.num_epochs = int(args.epochs)
    if args.max_train_events is not None:
        cfg.max_train_events = int(args.max_train_events)
    if args.max_val_events is not None:
        cfg.max_val_events = int(args.max_val_events)
    if args.resume_checkpoint is not None:
        cfg.resume_checkpoint_path = str(args.resume_checkpoint)

    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_seed{cfg.seed}"
    base_out = args.output_dir if args.output_dir is not None else Path(cfg.output_dir)
    run_dir = base_out / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir = str(run_dir)
    cfg.checkpoint_dir = str(run_dir / "checkpoints")
    cfg.log_dir = str(run_dir / "logs")
    cfg.validate()

    if cfg.standardizer_path is None:
        raise ValueError(
            "standardizer_path must be specified in YAML config or --standardizer-path."
        )
    standardizer = _load_verified_standardizer(Path(cfg.standardizer_path))

    # Build event source specs (zero Test partition access)
    cache_dir = Path(cfg.stream_cache_dir) if cfg.stream_cache_dir is not None else None
    if cache_dir is None and not args.auth_path.exists():
        raise FileNotFoundError(
            f"Neither --stream-cache-dir nor --auth-path '{args.auth_path}' exists."
        )

    def _make_train_source() -> Path | BinaryEventBatchIterator:
        if cache_dir is not None:
            return BinaryEventBatchIterator(
                cache_dir=cache_dir,
                split="train",
                min_time=TRAIN_START_TIME,
                max_time=TRAIN_END_TIME,
                max_events=cfg.max_train_events,
            )
        return args.auth_path

    def _make_val_source() -> Path | BinaryEventBatchIterator:
        if cache_dir is not None:
            return BinaryEventBatchIterator(
                cache_dir=cache_dir,
                split="validation",
                min_time=VAL_START_TIME,
                max_time=VAL_END_TIME,
                max_events=cfg.max_val_events,
            )
        return args.auth_path

    val_src_probe = _make_val_source()
    if isinstance(val_src_probe, BinaryEventBatchIterator):
        requires_disk_spill = val_src_probe.count_eligible_events() >= 250_000
    else:
        requires_disk_spill = (
            cfg.max_val_events is None
            and args.auth_path.exists()
            and args.auth_path.stat().st_size >= 64 * 1024**2
        )
    raw_eval_temp_dir = (
        args.eval_temp_dir if args.eval_temp_dir is not None else (run_dir / "eval_spill")
    )
    eval_temp_dir = validate_spill_directory(
        raw_eval_temp_dir,
        min_free_bytes=(4 * 1024**3 if requires_disk_spill else 64 * 1024**2),
        reject_tmpfs=(requires_disk_spill or args.eval_temp_dir is not None),
    )

    # Load strictly Validation-scoped ground truth keys [691200, 1036800) if present
    val_gt_keys: set[tuple[int, str, str, str]] | None = None
    if args.redteam_path is not None and args.redteam_path.exists():
        val_gt_keys = load_validation_only_keys(args.redteam_path)

    # Resolve total_steps accurately for Cosine/Linear LR scheduler horizon.
    # Recompute whenever CLI overrides change epoch count or training event cap.
    resolved_total_steps = cfg.total_optimizer_steps
    if (
        resolved_total_steps is None
        or args.max_train_events is not None
        or args.epochs is not None
    ):
        src = _make_train_source()
        num_batches_epoch = _count_timestamp_batches(
            src,
            min_time=TRAIN_START_TIME,
            max_time=TRAIN_END_TIME,
            batch_size=cfg.batch_size,
            max_events=cfg.max_train_events,
        )
        steps_per_epoch = math.ceil(
            max(1, num_batches_epoch) / max(1, cfg.gradient_accumulation_steps)
        )
        resolved_total_steps = steps_per_epoch * cfg.num_epochs

    pipe_cfg = PipelineConfig(
        batch_size=cfg.batch_size,
        fanout=list(cfg.fanout),
        num_negatives=cfg.num_negatives,
        negative_strategy=NegativeSamplingStrategy(cfg.negative_strategy.lower()),
        corruption_mode=CorruptionMode(cfg.corruption_mode.lower()),
        mixed_branches=(
            CorruptionMode(cfg.mixed_branches[0].lower()),
            CorruptionMode(cfg.mixed_branches[1].lower()),
        ),
        max_collision_retries=cfg.max_collision_retries,
        degree_power=cfg.degree_power,
        seed=cfg.seed,
        min_time=TRAIN_START_TIME,
        max_time=TRAIN_END_TIME,
        max_events=cfg.max_train_events,
        device="cpu",
        compact_tracker=cfg.compact_tracker,
        max_nodes=None,
        max_edges=None,
        e_subbatch_target=cfg.e_subbatch_target,
        emergency_max_nodes=cfg.emergency_max_nodes,
        emergency_max_edges=cfg.emergency_max_edges,
    )
    pipeline = TemporalTrainingDataPipeline(config=pipe_cfg)

    engine = GNNTrainingEngine(
        config=cfg,
        edge_standardizer=standardizer,
        total_steps=resolved_total_steps,
        neg_sampler=pipeline.neg_generator,
        neighbor_sampler=pipeline.sampler,
    )

    # Snapshot clean post-Train graph state so Validation can replay identically
    cached_train_end_state: dict[str, Any] | None = None
    val_eval_sampler = HeteroNeighborSampler(
        fanout=list(cfg.fanout),
        max_nodes=None,
        max_edges=None,
        seed=cfg.seed,
    )

    def _train_batch_gen(epoch: int) -> Any:
        nonlocal cached_train_end_state
        pipeline.reset_epoch_tracker()
        for batch in pipeline.stream_batches(_make_train_source()):
            yield batch
        if cached_train_end_state is None and cfg.compact_tracker:
            pipeline.tracker.indexer.freeze_training_vocabulary()
            cached_train_end_state = pipeline.tracker.to_state_dict()
            if args.save_train_end_state is not None:
                atomic_torch_save(cached_train_end_state, args.save_train_end_state)

    def _build_train_end_tracker_for_val() -> TemporalGraphTracker:
        if cached_train_end_state is not None:
            return TemporalGraphTracker.from_state_dict(cached_train_end_state)
        # Replay causal training prefix cleanly (no labels, no gradients) before validation
        t_replay = TemporalGraphTracker(compact_mode=True)
        src = _make_train_source()
        if isinstance(src, BinaryEventBatchIterator):
            batch_iter = src.iter_timestamp_batches(max_batch_size=cfg.batch_size)
        else:
            batch_iter = ChronologicalEventIterator(
                source=src,
                min_time=TRAIN_START_TIME,
                max_time=TRAIN_END_TIME,
                enforce_chronological=True,
                max_events=cfg.max_train_events,
            ).iter_timestamp_batches(max_batch_size=cfg.batch_size)
        for ts, ev_list, is_last in batch_iter:
            for _, ev in ev_list:
                t_replay.stage_event(
                    t=ts, user=ev.src_user, src_host=ev.src_computer, dst_host=ev.dst_computer
                )
            if is_last:
                t_replay.commit_timestamp_batch(ts)
        t_replay.indexer.freeze_training_vocabulary()
        return t_replay

    def _streaming_val(epoch: int) -> ValidationResult:
        val_tracker = _build_train_end_tracker_for_val()
        return engine.validator.evaluate_partition_streaming(
            epoch=epoch,
            split=SplitPartition.VAL,
            model=engine.model,
            scoring_head=engine.scoring_head,
            event_source=_make_val_source(),
            tracker=val_tracker,
            sampler=val_eval_sampler,
            ground_truth_keys=val_gt_keys,
            batch_size=cfg.batch_size,
            min_time=VAL_START_TIME,
            max_time=VAL_END_TIME,
            max_events=cfg.max_val_events,
            e_subbatch_target=cfg.e_subbatch_target,
            emergency_max_nodes=cfg.emergency_max_nodes,
            emergency_max_edges=cfg.emergency_max_edges,
            device=engine.device,
            temp_dir=eval_temp_dir,
        )

    cfg.to_yaml(run_dir / "resolved_config.yaml")
    start_utc = utc_now_iso()
    run_res = engine.fit(
        train_batch_generator_fn=_train_batch_gen,
        streaming_val_fn=_streaming_val,
        stop_after_epoch=args.stop_after_epoch,
    )
    end_utc = utc_now_iso()

    summary: dict[str, Any] = {
        "run_id": run_id,
        "started_at_utc": start_utc,
        "finished_at_utc": end_utc,
        "d4_boundaries": {
            "train": [D4_SPLIT_BOUNDARIES.train_start_time, D4_SPLIT_BOUNDARIES.train_end_time],
            "val": [D4_SPLIT_BOUNDARIES.val_start_time, D4_SPLIT_BOUNDARIES.val_end_time],
            "test": [D4_SPLIT_BOUNDARIES.test_start_time, D4_SPLIT_BOUNDARIES.test_end_time],
        },
        "test_partition_isolated": True,
        "model_architecture": run_res.model_architecture,
        "num_epochs_configured": cfg.num_epochs,
        "stop_after_epoch": args.stop_after_epoch,
        "total_epochs_trained": run_res.total_epochs_trained,
        "total_optimizer_steps": run_res.total_optimizer_steps,
        "best_epoch": run_res.best_epoch,
        "best_metric_name": run_res.best_metric_name,
        "best_metric_value": run_res.best_metric_value,
        "final_train_loss": run_res.final_train_loss,
        "stopped_early": run_res.stopped_early,
        "training_duration_seconds": run_res.training_duration_seconds,
        "latest_checkpoint_path": (
            str(run_res.latest_checkpoint_path) if run_res.latest_checkpoint_path else None
        ),
        "best_checkpoint_path": (
            str(run_res.best_checkpoint_path) if run_res.best_checkpoint_path else None
        ),
        "standardizer_path": cfg.standardizer_path,
        "standardizer_sha256": compute_file_sha256(Path(cfg.standardizer_path)),
        "eval_temp_dir": str(eval_temp_dir),
        "resolved_total_steps": resolved_total_steps,
        "subbatch_split_events": pipeline.sampler.metrics.subbatch_split_events,
        "val_subbatch_split_events": val_eval_sampler.metrics.subbatch_split_events,
        "software_versions": collect_software_versions(),
        "resources": collect_resource_telemetry(),
    }
    write_json_atomic(run_dir / "train_summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
