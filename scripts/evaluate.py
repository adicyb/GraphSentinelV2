"""Memory-bounded chronological evaluation script for GraphSentinel classical baselines.

Implements Phase 5.1 Stage 2, Stage 3, and Stage 5 under Decision D4 and Phase 4.5.0:
- Supports independent per-model (--model) and per-partition (--partition) execution.
- Uses batched inference (default batch_size=10,000) for Isolation Forest and One-Class SVM.
- Uses StreamingPartitionEvaluator for exact bounded-memory daily top-K and global rank
  distributions without retaining ScoredEvent lists in RAM.
- Reuses verified cached post-training/post-validation extractor states when valid to avoid
  replaying 133M+ upstream events unnecessarily.
- Saves full machine-readable reports, daily positive breakdowns, SHA-256 checksums,
  software versions, and runtime/memory telemetry.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.evaluation.budget_eval import (
    ALERT_BUDGETS_PER_DAY,
    D4_AUTHORITATIVE_PARTITION_POSITIVES,
    PartitionEvaluationReport,
)
from graphsentinel.evaluation.redteam_inspection import dedupe_rows, read_redteam
from graphsentinel.evaluation.streaming_eval import StreamingPartitionEvaluator
from graphsentinel.features.behavioral import (
    NUMERIC_FEATURE_NAMES,
    StreamingBehavioralExtractor,
)
from graphsentinel.ingestion.lanl.auth import iter_auth
from graphsentinel.models.first_seen_edge import FirstSeenEdgeBaseline
from graphsentinel.models.isolation_forest import IsolationForestBaseline
from graphsentinel.models.one_class_svm import OneClassSVMBaseline
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    ChronologicalStreamValidator,
    get_split_partition,
)
from graphsentinel.utils.provenance import (
    collect_resource_telemetry,
    collect_software_versions,
    compute_file_sha256,
    compute_json_sha256,
    get_path_size_bytes,
    get_peak_ram_mb,
    utc_now_iso,
    write_json_atomic,
)

MODEL_KEY_TO_NAME: dict[str, str] = {
    "first_seen_edge": "FirstSeenEdge",
    "isolation_forest": "IsolationForest",
    "one_class_svm": "OneClassSVM",
}
MODEL_NAME_TO_KEY: dict[str, str] = {v: k for k, v in MODEL_KEY_TO_NAME.items()}


def load_ground_truth_keys(redteam_path: Path) -> set[tuple[int, str, str, str]]:
    """Load unique Red Team compromise keys (time, user, src_comp, dst_comp)."""
    raw_rows, _ = read_redteam(redteam_path)
    unique_rows, _ = dedupe_rows(raw_rows)
    # Match against Auth primary key: (time, src_user, src_comp, dst_comp)
    return {(r.time, r.user, r.src, r.dst) for r in unique_rows}


def _source_signature(auth_path: Path) -> dict[str, Any]:
    resolved = auth_path.resolve()
    stat = resolved.stat()
    return {
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _normalize_partition(partition: str) -> str:
    p = partition.lower().strip()
    if p == "val":
        return "validation"
    if p not in ("validation", "test", "both"):
        raise ValueError(
            f"Unsupported partition '{partition}'. Expected 'validation', 'test', or 'both'."
        )
    return p


def _try_load_cached_extractor(
    state_path: Path,
    expected_sig: dict[str, Any],
    expected_partition: str,
    expected_logon_only: bool,
) -> StreamingBehavioralExtractor | None:
    if not state_path.exists():
        return None
    try:
        extractor, meta = StreamingBehavioralExtractor.load_state(state_path)
    except Exception:
        return None

    if meta.get("source_signature") != expected_sig:
        return None
    if meta.get("partition") != expected_partition:
        return None
    if meta.get("logon_only") != expected_logon_only:
        return None
    if meta.get("max_train_rows") is not None:
        return None
    return extractor


def _try_load_cached_first_seen_val(
    state_path: Path,
    expected_sig: dict[str, Any],
    expected_logon_only: bool,
    train_model_sha: str,
) -> FirstSeenEdgeBaseline | None:
    meta_path = state_path.with_suffix(".meta.json")
    if not state_path.exists() or not meta_path.exists():
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if meta.get("source_signature") != expected_sig:
        return None
    if meta.get("logon_only") != expected_logon_only:
        return None
    if meta.get("train_model_sha256") != train_model_sha:
        return None
    return FirstSeenEdgeBaseline.load(state_path)


def _model_config_dict(model_key: str, model_obj: Any) -> dict[str, Any]:
    if model_key == "first_seen_edge":
        return {
            "update_during_eval": bool(model_obj.update_during_eval),
            "known_edges_at_train_end": int(model_obj.n_edges_at_train_end),
        }
    if model_key == "isolation_forest":
        return {
            "n_estimators": int(model_obj.n_estimators),
            "contamination": model_obj.contamination,
            "max_samples": model_obj.max_samples,
            "random_state": int(model_obj.random_state),
            "n_train_samples": int(model_obj.n_train_samples_),
        }
    return {
        "kernel": model_obj.kernel,
        "gamma": model_obj.gamma,
        "nu": float(model_obj.nu),
        "max_train_samples": int(model_obj.max_train_samples),
        "actual_train_samples": int(model_obj.actual_train_samples_),
        "random_state": int(model_obj.random_state),
        "sampling_strategy": model_obj.sampling_strategy_,
    }


def run_evaluation_pipeline(
    auth_path: Path,
    redteam_path: Path,
    models_dir: Path,
    output_dir: Path,
    max_events_to_score: int | None = None,
    logon_only: bool = True,
    authoritative_partition_positives: dict[SplitPartition, int] | None = None,
    model: str = "all",
    partition: str = "both",
    batch_size: int = 10_000,
    cache_dir: Path | None = None,
    use_cached_state: bool = True,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Execute bounded-memory chronological evaluation over validation and/or test partitions."""
    if model != "all" and model not in MODEL_KEY_TO_NAME:
        raise ValueError(
            f"Unsupported model '{model}'. Expected 'all' or one of {tuple(MODEL_KEY_TO_NAME)}."
        )
    norm_partition = _normalize_partition(partition)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    started_at_utc = utc_now_iso()
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_cache_dir = cache_dir if cache_dir is not None else (models_dir / "cache")

    selected_keys = list(MODEL_KEY_TO_NAME.keys()) if model == "all" else [model]
    selected_names = [MODEL_KEY_TO_NAME[k] for k in selected_keys]
    needs_tabular = any(k in ("isolation_forest", "one_class_svm") for k in selected_keys)

    # 1. Load Ground Truth (strictly for offline evaluation metrics, never training/features)
    gt_keys = load_ground_truth_keys(redteam_path)
    print(f"Loaded {len(gt_keys)} unique Red Team evaluation keys from {redteam_path}")

    # 2. Load requested fitted models
    first_seen: FirstSeenEdgeBaseline | None = None
    if_model: IsolationForestBaseline | None = None
    oc_model: OneClassSVMBaseline | None = None
    model_paths: dict[str, Path] = {}
    model_checksums: dict[str, str] = {}
    model_configs: dict[str, dict[str, Any]] = {}

    if "first_seen_edge" in selected_keys:
        p = models_dir / "first_seen_edge.pkl"
        first_seen = FirstSeenEdgeBaseline.load(p)
        model_paths["FirstSeenEdge"] = p
        model_checksums["FirstSeenEdge"] = compute_file_sha256(p)
        model_configs["FirstSeenEdge"] = _model_config_dict("first_seen_edge", first_seen)

    if "isolation_forest" in selected_keys:
        p = models_dir / "isolation_forest.pkl"
        if_model = IsolationForestBaseline.load(p)
        model_paths["IsolationForest"] = p
        model_checksums["IsolationForest"] = compute_file_sha256(p)
        model_configs["IsolationForest"] = _model_config_dict("isolation_forest", if_model)

    if "one_class_svm" in selected_keys:
        p = models_dir / "one_class_svm.pkl"
        oc_model = OneClassSVMBaseline.load(p)
        model_paths["OneClassSVM"] = p
        model_checksums["OneClassSVM"] = compute_file_sha256(p)
        model_configs["OneClassSVM"] = _model_config_dict("one_class_svm", oc_model)

    val_start = D4_SPLIT_BOUNDARIES.val_start_time  # 691,200s
    val_end = D4_SPLIT_BOUNDARIES.val_end_time  # 1,036,800s
    test_start = D4_SPLIT_BOUNDARIES.test_start_time  # 1,036,800s
    test_end = D4_SPLIT_BOUNDARIES.test_end_time  # 1,296,000s

    eval_parts: list[tuple[str, SplitPartition]] = []
    if norm_partition in ("validation", "both"):
        eval_parts.append(("validation", SplitPartition.VAL))
    if norm_partition in ("test", "both"):
        eval_parts.append(("test", SplitPartition.TEST))

    stream_cutoff_end = val_end if norm_partition == "validation" else test_end
    src_sig = _source_signature(auth_path)

    # 3. Check cached state reuse
    extractor: StreamingBehavioralExtractor | None = None
    skip_until_time = 0
    first_seen_replayed_val = False

    if norm_partition in ("validation", "both"):
        if needs_tabular:
            if use_cached_state and max_events_to_score is None:
                extractor = _try_load_cached_extractor(
                    effective_cache_dir / "extractor_train_state.pkl",
                    expected_sig=src_sig,
                    expected_partition="train",
                    expected_logon_only=logon_only,
                )
            if extractor is not None:
                skip_until_time = val_start
                print(
                    "Resuming StreamingBehavioralExtractor from cached post-train state "
                    f"(fast-skipping t < {val_start}s)."
                )
            else:
                extractor = StreamingBehavioralExtractor()
        else:
            # First-Seen-Edge alone has seen_host_edges loaded from first_seen_edge.pkl
            skip_until_time = val_start
    else:
        # partition == "test"
        if needs_tabular:
            if use_cached_state and max_events_to_score is None:
                extractor = _try_load_cached_extractor(
                    effective_cache_dir / "extractor_val_state.pkl",
                    expected_sig=src_sig,
                    expected_partition="validation",
                    expected_logon_only=logon_only,
                )
                if extractor is not None:
                    skip_until_time = test_start
                    print(
                        "Resuming StreamingBehavioralExtractor from cached post-validation state "
                        f"(fast-skipping t < {test_start}s)."
                    )
                else:
                    extractor = _try_load_cached_extractor(
                        effective_cache_dir / "extractor_train_state.pkl",
                        expected_sig=src_sig,
                        expected_partition="train",
                        expected_logon_only=logon_only,
                    )
                    if extractor is not None:
                        skip_until_time = val_start
                        print(
                            "Resuming StreamingBehavioralExtractor from cached post-train state "
                            f"(fast-skipping t < {val_start}s)."
                        )
            if extractor is None:
                extractor = StreamingBehavioralExtractor()

        if first_seen is not None:
            if first_seen.update_during_eval:
                cached_fs = (
                    _try_load_cached_first_seen_val(
                        effective_cache_dir / "first_seen_val_state.pkl",
                        expected_sig=src_sig,
                        expected_logon_only=logon_only,
                        train_model_sha=model_checksums["FirstSeenEdge"],
                    )
                    if (use_cached_state and max_events_to_score is None)
                    else None
                )
                if cached_fs is not None:
                    first_seen = cached_fs
                    first_seen_replayed_val = True
                    if not needs_tabular:
                        skip_until_time = test_start
                else:
                    # Propagate cumulative FirstSeenEdge state across Validation [691200, 1036800)
                    skip_until_time = (
                        min(skip_until_time, val_start) if needs_tabular else val_start
                    )
            elif not needs_tabular:
                skip_until_time = test_start

    # 4. Initialize bounded-memory StreamingPartitionEvaluator per (partition, model)
    evaluators: dict[str, dict[str, StreamingPartitionEvaluator]] = {}
    for part_name, part_split in eval_parts:
        auth_pos = (
            authoritative_partition_positives.get(part_split)
            if authoritative_partition_positives is not None
            else D4_AUTHORITATIVE_PARTITION_POSITIVES.get(part_split)
        )
        evaluators[part_name] = {
            m_name: StreamingPartitionEvaluator(
                split=part_split,
                model_name=m_name,
                ground_truth_keys=gt_keys,
                budgets_per_day=ALERT_BUDGETS_PER_DAY,
                authoritative_partition_positives=auth_pos,
                is_partial_evaluation=(max_events_to_score is not None),
            )
            for m_name in selected_names
        }

    # 5. Stream authentication events, extract causal features, and score in batches
    n_features = len(NUMERIC_FEATURE_NAMES)
    pending_events: dict[str, list[AuthEvent]] = {p: [] for p, _ in eval_parts}
    pending_feats: dict[str, list[np.ndarray]] = {p: [] for p, _ in eval_parts}

    def _flush_tabular_batch(part_name: str) -> None:
        evs = pending_events[part_name]
        if not evs:
            return
        X_batch = np.stack(pending_feats[part_name], axis=0).astype(np.float32, copy=False)
        if if_model is not None:
            if_scores = if_model.predict_scores(X_batch, batch_size=batch_size)
            evaluators[part_name]["IsolationForest"].add_auth_batch(evs, if_scores)
        if oc_model is not None:
            oc_scores = oc_model.predict_scores(X_batch, batch_size=batch_size)
            evaluators[part_name]["OneClassSVM"].add_auth_batch(evs, oc_scores)
        evs.clear()
        pending_feats[part_name].clear()

    def _save_post_val_caches() -> None:
        if max_events_to_score is not None or not use_cached_state:
            return
        if extractor is not None:
            ext_val_path = effective_cache_dir / "extractor_val_state.pkl"
            if not ext_val_path.exists():
                extractor.save_state(
                    ext_val_path,
                    metadata={
                        "source_signature": src_sig,
                        "partition": "validation",
                        "val_end_time_seconds": val_end,
                        "max_train_rows": None,
                        "logon_only": logon_only,
                    },
                )
        if first_seen is not None and first_seen.update_during_eval:
            fs_val_path = effective_cache_dir / "first_seen_val_state.pkl"
            first_seen.save(fs_val_path)
            write_json_atomic(
                fs_val_path.with_suffix(".meta.json"),
                {
                    "source_signature": src_sig,
                    "logon_only": logon_only,
                    "train_model_sha256": model_checksums["FirstSeenEdge"],
                },
            )

    print(
        f"Evaluating models={selected_names} on partition={norm_partition} "
        f"(skip_until={skip_until_time}s, cutoff={stream_cutoff_end}s, batch_size={batch_size})..."
    )
    events_scored = 0
    partition_scored_counts: dict[str, int] = {p: 0 for p, _ in eval_parts}
    time_validator = ChronologicalStreamValidator()
    val_caches_saved = False

    try:
        for _, record in iter_auth(auth_path):
            time_validator.check(record.time, context="evaluation stream")
            t = record.time
            if t >= stream_cutoff_end:
                break

            if t < skip_until_time:
                continue

            auth_ev = AuthEvent.from_record(record)
            part = get_split_partition(t)

            if part == SplitPartition.TRAIN:
                if extractor is not None:
                    extractor.extract_and_update(auth_ev)
                if first_seen is not None:
                    first_seen.seen_host_edges.add((auth_ev.src_computer, auth_ev.dst_computer))
                continue

            # Save post-validation cache cleanly once stream enters Test
            if part == SplitPartition.TEST and not val_caches_saved:
                if "validation" in pending_events:
                    _flush_tabular_batch("validation")
                _save_post_val_caches()
                val_caches_saved = True

            # Handle Validation rows when running partition == "test" without cached val state
            if part == SplitPartition.VAL and norm_partition == "test":
                if extractor is not None and skip_until_time < test_start:
                    extractor.extract_and_update(auth_ev)
                if (
                    first_seen is not None
                    and not first_seen_replayed_val
                    and first_seen.update_during_eval
                    and (not logon_only or auth_ev.is_logon)
                ):
                    first_seen.score_event(auth_ev)
                continue

            # Target evaluation partition (VAL or TEST)
            if logon_only and not auth_ev.is_logon:
                if extractor is not None:
                    extractor.extract_and_update(auth_ev)
                continue

            part_name = "validation" if part == SplitPartition.VAL else "test"

            if first_seen is not None:
                fs_score = first_seen.score_event(auth_ev)
                evaluators[part_name]["FirstSeenEdge"].add_scored_record(
                    time=auth_ev.time,
                    src_user=auth_ev.src_user,
                    src_computer=auth_ev.src_computer,
                    dst_computer=auth_ev.dst_computer,
                    score=fs_score,
                )

            if needs_tabular and extractor is not None:
                feats = extractor.extract_and_update(auth_ev)
                vec = feats.to_feature_vector()
                if vec.shape != (n_features,):
                    raise ValueError(f"Expected {n_features} features, got {vec.shape}")
                pending_events[part_name].append(auth_ev)
                pending_feats[part_name].append(vec)
                if len(pending_events[part_name]) >= batch_size:
                    _flush_tabular_batch(part_name)

            events_scored += 1
            partition_scored_counts[part_name] += 1
            if max_events_to_score is not None and events_scored >= max_events_to_score:
                print(f"Reached score evaluation limit ({max_events_to_score:,} events).")
                break

        for part_name, _ in eval_parts:
            _flush_tabular_batch(part_name)

        if norm_partition == "validation" and not val_caches_saved:
            _save_post_val_caches()

        total_eval_duration = time.perf_counter() - t_start
        finished_at_utc = utc_now_iso()
        peak_ram_mb = get_peak_ram_mb()
        resource_telemetry = collect_resource_telemetry()
        software_versions = collect_software_versions()
        print(
            f"Evaluated {events_scored:,} candidate events in {total_eval_duration:.2f}s "
            f"(peak RSS: {peak_ram_mb:.1f} MB)."
        )

        # 6. Finalize exact reports and persist per-model + consolidated JSON artifacts
        is_partial = max_events_to_score is not None
        window_start = val_start if norm_partition in ("validation", "both") else test_start
        results: dict[str, Any] = {
            "model_selector": model,
            "partition_selector": norm_partition,
            "evaluation_window_seconds": [window_start, stream_cutoff_end],
            "total_scored_events": events_scored,
            "is_partial_evaluation": is_partial,
            "batch_size": batch_size,
            "logon_only": logon_only,
            "random_seed": random_seed,
            "software_versions": software_versions,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "evaluation_duration_seconds": round(total_eval_duration, 2),
            "peak_ram_mb": round(peak_ram_mb, 2),
            "resource_telemetry": resource_telemetry,
            "partitions": {},
            "daily_breakdowns": {},
        }

        for part_name, part_split in eval_parts:
            part_results: dict[str, Any] = {}
            part_daily: dict[str, Any] = {}
            d4_bounds = (
                [val_start, val_end] if part_split == SplitPartition.VAL else [test_start, test_end]
            )
            for model_key, model_name in zip(selected_keys, selected_names, strict=True):
                ev_obj = evaluators[part_name][model_name]
                if partition_scored_counts[part_name] == 0:
                    part_results[model_name] = {"warning": "No events scored for partition"}
                    continue

                rep: PartitionEvaluationReport = ev_obj.finalize()
                rep_dict = rep.to_dict()
                daily_dict = ev_obj.get_daily_breakdown()

                part_results[model_name] = rep_dict
                part_daily[model_name] = daily_dict

                per_model_payload: dict[str, Any] = {
                    "model_key": model_key,
                    "model_name": model_name,
                    "model_config": model_configs[model_name],
                    "model_path": str(model_paths[model_name]),
                    "model_sha256": model_checksums[model_name],
                    "partition": part_name,
                    "d4_bounds": d4_bounds,
                    "dataset_path": str(auth_path),
                    "redteam_path": str(redteam_path),
                    "logon_only": logon_only,
                    "batch_size": batch_size,
                    "random_seed": random_seed,
                    "software_versions": software_versions,
                    "started_at_utc": started_at_utc,
                    "finished_at_utc": finished_at_utc,
                    "evaluation_duration_seconds": round(total_eval_duration, 2),
                    "peak_ram_mb": round(peak_ram_mb, 2),
                    "resource_telemetry": resource_telemetry,
                    "disk_usage_bytes": get_path_size_bytes(output_dir),
                    "report": rep_dict,
                    "daily_breakdown": daily_dict,
                }
                per_model_payload["output_sha256"] = compute_json_sha256(per_model_payload)
                per_model_path = output_dir / f"eval_{model_key}_{part_name}.json"
                write_json_atomic(per_model_path, per_model_payload)
                print(f"Saved per-model evaluation report to {per_model_path}")

            results["partitions"][part_name] = part_results
            results["daily_breakdowns"][part_name] = part_daily

        results["disk_usage_bytes"] = get_path_size_bytes(output_dir)
        results["output_sha256"] = compute_json_sha256(results)

        if model == "all" and norm_partition == "both":
            report_path = output_dir / "baselines_evaluation_report.json"
            write_json_atomic(report_path, results)
            print(f"Consolidated evaluation report saved to {report_path}")
        else:
            scoped_path = output_dir / f"evaluation_{model}_{norm_partition}_summary.json"
            write_json_atomic(scoped_path, results)
            print(f"Scoped evaluation summary saved to {scoped_path}")

        return results
    finally:
        for part_map in evaluators.values():
            for ev_obj in part_map.values():
                ev_obj.cleanup()


def main() -> None:
    """CLI entrypoint for baseline evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate GraphSentinel baselines.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["first_seen_edge", "isolation_forest", "one_class_svm", "all"],
        default="all",
        help="Baseline model to evaluate independently or 'all'",
    )
    parser.add_argument(
        "--partition",
        type=str,
        choices=["validation", "val", "test", "both"],
        default="both",
        help="Chronological evaluation partition",
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to LANL auth.txt.gz",
    )
    parser.add_argument(
        "--redteam-path",
        type=Path,
        default=Path("data/raw/lanl/redteam.txt.gz"),
        help="Path to LANL redteam.txt.gz",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Directory containing serialized models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis"),
        help="Directory to save evaluation reports",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory containing cached extractor/first_seen state snapshots",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Batch size for tabular model inference (default: 10000)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum candidate events to score (for benchmarking / testing)",
    )
    parser.add_argument(
        "--all-orientations",
        action="store_true",
        help="Include all orientation events instead of LogOn-only",
    )
    parser.add_argument(
        "--no-cached-state",
        action="store_true",
        help="Disable cached post-train/post-validation extractor state reuse",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed metadata recorded with evaluation run",
    )
    args = parser.parse_args()

    run_evaluation_pipeline(
        auth_path=args.auth_path,
        redteam_path=args.redteam_path,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        max_events_to_score=args.max_events,
        logon_only=not args.all_orientations,
        model=args.model,
        partition=args.partition,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        use_cached_state=not args.no_cached_state,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
