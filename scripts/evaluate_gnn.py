#!/usr/bin/env python3
"""Standalone frozen GNN evaluation script under Decisions A10 and D4.

Evaluates a frozen trained GNN checkpoint (HeteroGraphSAGE or HeteroGAT) independently
on either the Validation [691200, 1036800) or held-out Test [1036800, 1296000) partition:
- Uses torch.no_grad() and eval() mode exclusively (zero training/fitting/updates).
- Scores 100% of eligible LOGON candidate rows (including unseen cold-start entities).
- Preserves exact Phase 4.5.0 deterministic tie-breaking and Phase 5.1 StreamingPartitionEvaluator.
- Completely decoupled from NegativeSampler (zero cold-start candidate drops).
- Never uses Test labels for model selection, hyperparameter tuning, or fitting.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

from graphsentinel.evaluation.budget_eval import ALERT_BUDGETS_PER_DAY
from graphsentinel.evaluation.redteam_inspection import dedupe_rows, read_redteam
from graphsentinel.evaluation.streaming_eval import validate_spill_directory
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import BaseHeteroGNN, TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.training.checkpoint import CheckpointManager, atomic_torch_save
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import BinaryEventBatchIterator
from graphsentinel.training.validator import ValidationEvaluator
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    TRAIN_END_TIME,
    TRAIN_START_TIME,
)
from graphsentinel.utils.provenance import (
    collect_resource_telemetry,
    collect_software_versions,
    compute_file_sha256,
    utc_now_iso,
    write_json_atomic,
)


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen GraphSentinel GNN checkpoint on D4 validation or test partition."
        ),
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to frozen GNN checkpoint."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML TrainingConfig to verify compatibility against checkpoint.",
    )
    parser.add_argument(
        "--partition",
        type=str,
        required=True,
        choices=["validation", "val", "test"],
        help="Target D4 partition ('validation' or 'test').",
    )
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
        help="Path to Red Team ground truth keys.",
    )
    parser.add_argument(
        "--stream-cache-dir",
        type=Path,
        default=None,
        help="Optional pre-built binary LogOn shard directory.",
    )
    parser.add_argument(
        "--standardizer-path",
        type=Path,
        default=None,
        help="Override path to frozen training-fitted EdgeFeatureStandardizer.",
    )
    parser.add_argument(
        "--initial-graph-state",
        type=Path,
        default=None,
        help="Optional saved compact tracker state right before the target partition starts.",
    )
    parser.add_argument(
        "--save-end-graph-state",
        type=Path,
        default=None,
        help="Optional path to persist compact tracker state at end of evaluated partition.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/gnn_eval"),
        help="Directory to write evaluation JSON report and provenance.",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Override execution device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Target timestamp micro-batch size."
    )
    parser.add_argument(
        "--e-subbatch-target",
        type=int,
        default=90_000,
        help="Deterministic same-timestamp midpoint split threshold.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Optional bounded ceiling on evaluated partition LOGON rows (for diagnostics).",
    )
    parser.add_argument(
        "--eval-temp-dir",
        type=Path,
        default=None,
        help=(
            "Explicit NVMe/disk-backed directory for StreamingPartitionEvaluator spill files "
            "(default: <output_dir>/eval_spill)."
        ),
    )
    return parser.parse_args()


def _normalize_split(partition_str: str) -> SplitPartition:
    norm = partition_str.strip().lower()
    if norm in ("val", "validation"):
        return SplitPartition.VAL
    if norm == "test":
        return SplitPartition.TEST
    raise ValueError(f"Unsupported partition '{partition_str}'.")


def _partition_bounds(split: SplitPartition) -> tuple[int, int]:
    if split == SplitPartition.VAL:
        return D4_SPLIT_BOUNDARIES.val_start_time, D4_SPLIT_BOUNDARIES.val_end_time
    if split == SplitPartition.TEST:
        return D4_SPLIT_BOUNDARIES.test_start_time, D4_SPLIT_BOUNDARIES.test_end_time
    return D4_SPLIT_BOUNDARIES.train_start_time, D4_SPLIT_BOUNDARIES.train_end_time


def _load_partition_keys(
    redteam_path: Path, split: SplitPartition
) -> set[tuple[int, str, str, str]]:
    min_t, max_t = _partition_bounds(split)
    raw_rows, _ = read_redteam(redteam_path)
    unique_rows, _ = dedupe_rows(raw_rows)
    return {
        (r.time, r.user, r.src, r.dst)
        for r in unique_rows
        if min_t <= r.time < max_t
    }


def _replay_prerequisite_history(
    target_start_time: int,
    auth_path: Path,
    cache_dir: Path | None,
    batch_size: int,
) -> TemporalGraphTracker:
    """Chronologically build causal [0, target_start_time) state with zero labels."""
    tracker = TemporalGraphTracker(compact_mode=True)
    splits_to_replay: list[tuple[str, int, int]] = []
    if target_start_time > TRAIN_START_TIME:
        train_bound = min(target_start_time, TRAIN_END_TIME)
        splits_to_replay.append(("train", TRAIN_START_TIME, train_bound))
    if target_start_time > TRAIN_END_TIME:
        splits_to_replay.append(("validation", TRAIN_END_TIME, target_start_time))

    frozen_train = False
    for split_name, s_min, s_max in splits_to_replay:
        if cache_dir is not None:
            it = BinaryEventBatchIterator(
                cache_dir=cache_dir,
                split=split_name,
                min_time=s_min,
                max_time=s_max,
            ).iter_timestamp_batches(max_batch_size=batch_size)
        else:
            it = ChronologicalEventIterator(
                source=auth_path,
                min_time=s_min,
                max_time=s_max,
                enforce_chronological=True,
            ).iter_timestamp_batches(max_batch_size=batch_size)

        for ts, ev_list, is_last in it:
            for _, ev in ev_list:
                tracker.stage_event(
                    t=ts, user=ev.src_user, src_host=ev.src_computer, dst_host=ev.dst_computer
                )
            if is_last:
                tracker.commit_timestamp_batch(ts)

        if split_name == "train" and not frozen_train:
            tracker.indexer.freeze_training_vocabulary()
            frozen_train = True

    return tracker


def _instantiate_model_from_config(
    cfg: TrainingConfig,
    standardizer: EdgeFeatureStandardizer | None,
) -> tuple[BaseHeteroGNN, TripartiteEventScoringHead]:
    arch = cfg.model_type.lower()
    if arch == "graphsage":
        model: BaseHeteroGNN = HeteroGraphSAGE(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            user_feat_dim=cfg.user_feat_dim,
            host_feat_dim=cfg.host_feat_dim,
            edge_attr_dim=cfg.edge_attr_dim,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            edge_standardizer=standardizer,
        )
    elif arch == "gat":
        model = HeteroGAT(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            head_dim=cfg.head_dim,
            user_feat_dim=cfg.user_feat_dim,
            host_feat_dim=cfg.host_feat_dim,
            edge_attr_dim=cfg.edge_attr_dim,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            negative_slope=cfg.negative_slope,
            edge_standardizer=standardizer,
        )
    else:
        raise ValueError(f"Unsupported model architecture '{cfg.model_type}'.")

    head = TripartiteEventScoringHead(
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        negative_slope=cfg.negative_slope,
    )
    return model, head


def main() -> int:
    """Execute standalone frozen GNN evaluation under Decision D4."""
    args = parse_args()
    t0 = time.perf_counter()
    started_utc = utc_now_iso()

    split = _normalize_split(args.partition)
    split_start, split_end = _partition_bounds(split)

    ckpt_mgr = CheckpointManager(checkpoint_dir=args.checkpoint.parent)
    ckpt = ckpt_mgr.load(args.checkpoint, map_location="cpu")

    if args.config is not None:
        cfg = TrainingConfig.from_yaml(args.config)
        ckpt_mgr.verify_compatibility(ckpt, cfg)
    else:
        cfg = TrainingConfig.from_dict(ckpt.config)

    std_path_str = str(args.standardizer_path) if args.standardizer_path else cfg.standardizer_path
    if std_path_str is None:
        raise ValueError(
            "EdgeFeatureStandardizer path must be provided via config or --standardizer-path."
        )
    std_path = Path(std_path_str)
    if not std_path.exists():
        raise FileNotFoundError(f"Frozen EdgeFeatureStandardizer not found: {std_path}")
    standardizer = EdgeFeatureStandardizer.load(std_path)
    if not standardizer.is_fitted or float(standardizer.train_end_time) != float(TRAIN_END_TIME):
        raise ValueError(f"Invalid or unfitted standardizer at '{std_path}'.")
    standardizer.eval()

    target_dev_str = args.device or cfg.device
    device = (
        torch.device("cpu")
        if (target_dev_str == "cuda" and not torch.cuda.is_available())
        else torch.device(target_dev_str)
    )

    standardizer.to(device)
    model, scoring_head = _instantiate_model_from_config(cfg, standardizer)
    model.load_state_dict(ckpt.model_state_dict)
    scoring_head.load_state_dict(ckpt.scoring_head_state_dict)
    model.to(device)
    scoring_head.to(device)
    model.eval()
    scoring_head.eval()

    cache_dir = Path(args.stream_cache_dir) if args.stream_cache_dir else (
        Path(cfg.stream_cache_dir) if cfg.stream_cache_dir else None
    )

    if args.initial_graph_state is not None:
        state_data = torch.load(args.initial_graph_state, map_location="cpu", weights_only=False)
        tracker = TemporalGraphTracker.from_state_dict(state_data)
    else:
        tracker = _replay_prerequisite_history(
            target_start_time=split_start,
            auth_path=args.auth_path,
            cache_dir=cache_dir,
            batch_size=args.batch_size,
        )

    if cache_dir is not None:
        event_source: Path | BinaryEventBatchIterator = BinaryEventBatchIterator(
            cache_dir=cache_dir,
            split=split.value,
            min_time=split_start,
            max_time=split_end,
            max_events=args.max_events,
        )
    else:
        event_source = args.auth_path

    gt_keys: set[tuple[int, str, str, str]] | None = None
    if args.redteam_path is not None and args.redteam_path.exists():
        gt_keys = _load_partition_keys(args.redteam_path, split)

    sampler = HeteroNeighborSampler(
        fanout=list(cfg.fanout),
        max_nodes=None,
        max_edges=None,
        seed=cfg.seed,
    )
    evaluator = ValidationEvaluator(budgets_per_day=ALERT_BUDGETS_PER_DAY)

    raw_eval_temp_dir = (
        args.eval_temp_dir if args.eval_temp_dir is not None else (args.output_dir / "eval_spill")
    )
    if isinstance(event_source, BinaryEventBatchIterator):
        requires_disk_spill = event_source.count_eligible_events() >= 250_000
    else:
        requires_disk_spill = (
            args.max_events is None
            and args.auth_path.exists()
            and args.auth_path.stat().st_size >= 64 * 1024**2
        )
    eval_temp_dir = validate_spill_directory(
        raw_eval_temp_dir,
        min_free_bytes=(4 * 1024**3 if requires_disk_spill else 64 * 1024**2),
        reject_tmpfs=(requires_disk_spill or args.eval_temp_dir is not None),
    )

    eval_res = evaluator.evaluate_partition_streaming(
        epoch=ckpt.epoch,
        split=split,
        model=model,
        scoring_head=scoring_head,
        event_source=event_source,
        tracker=tracker,
        sampler=sampler,
        ground_truth_keys=gt_keys,
        batch_size=args.batch_size,
        min_time=split_start,
        max_time=split_end,
        max_events=args.max_events,
        e_subbatch_target=args.e_subbatch_target,
        emergency_max_nodes=cfg.emergency_max_nodes,
        emergency_max_edges=cfg.emergency_max_edges,
        device=device,
        temp_dir=eval_temp_dir,
    )

    if args.save_end_graph_state is not None:
        atomic_torch_save(tracker.to_state_dict(), args.save_end_graph_state)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{cfg.model_type.lower()}_{split.value}_evaluation.json"

    payload: dict[str, Any] = {
        "model_architecture": cfg.model_type.lower(),
        "split": split.value,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": compute_file_sha256(args.checkpoint),
        "checkpoint_schema_version": ckpt.schema_version,
        "checkpoint_epoch": ckpt.epoch,
        "standardizer_path": str(std_path),
        "standardizer_sha256": compute_file_sha256(std_path),
        "eval_temp_dir": str(eval_temp_dir),
        "started_at_utc": started_utc,
        "finished_at_utc": utc_now_iso(),
        "device": str(device),
        "total_candidate_events": eval_res.total_val_events,
        "subbatch_split_events": sampler.metrics.subbatch_split_events,
        "metrics": eval_res.to_dict(),
        "software_versions": collect_software_versions(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "resources": collect_resource_telemetry(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        payload["cuda_peak_allocated_mb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024**2), 2
        )
        payload["cuda_peak_reserved_mb"] = round(
            torch.cuda.max_memory_reserved(device) / (1024**2), 2
        )

    write_json_atomic(out_path, payload)
    print(f"Saved {cfg.model_type} {split.value} evaluation report -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
