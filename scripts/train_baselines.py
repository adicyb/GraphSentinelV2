"""Memory-bounded baseline anomaly detection training pipeline for GraphSentinel.

Implements Phase 5.1 Stage 1 & Stage 5 under Decision D4:
- Fits First-Seen-Edge, Isolation Forest, and One-Class SVM independently or together
  strictly on the Training Split [0, 691200)s without temporal lookahead or label leakage.
- Replaces in-memory feature lists and np.stack() with chunked float32 binary writing
  backed by read-only np.memmap for bounded RAM on the 56,290,254 training LOGON rows.
- Persists post-training StreamingBehavioralExtractor state and verified SHA-256 checksums
  so independent validation/test runs avoid replaying training feature extraction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.features.behavioral import (
    NUMERIC_FEATURE_NAMES,
    StreamingBehavioralExtractor,
)
from graphsentinel.ingestion.lanl.auth import iter_auth
from graphsentinel.models.first_seen_edge import FirstSeenEdgeBaseline
from graphsentinel.models.isolation_forest import IsolationForestBaseline
from graphsentinel.models.one_class_svm import OneClassSVMBaseline
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    ChronologicalStreamValidator,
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

SUPPORTED_BASELINE_MODELS: tuple[str, ...] = (
    "first_seen_edge",
    "isolation_forest",
    "one_class_svm",
)


def _source_signature(auth_path: Path) -> dict[str, Any]:
    resolved = auth_path.resolve()
    stat = resolved.stat()
    return {
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _load_valid_feature_cache(
    cache_dir: Path,
    auth_path: Path,
    train_end_time: int,
    max_train_rows: int | None,
    logon_only: bool,
) -> dict[str, Any] | None:
    meta_path = cache_dir / "train_features_meta.json"
    bin_path = cache_dir / "train_features.f32"
    if not meta_path.exists() or not bin_path.exists():
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    expected_sig = _source_signature(auth_path)
    if meta.get("source_signature") != expected_sig:
        return None
    if meta.get("train_end_time_seconds") != train_end_time:
        return None
    if meta.get("max_train_rows") != max_train_rows:
        return None
    if meta.get("logon_only") != logon_only:
        return None
    if meta.get("dtype") != "float32":
        return None
    if meta.get("feature_names") != list(NUMERIC_FEATURE_NAMES):
        return None

    cand_count = int(meta.get("candidate_rows", -1))
    n_feats = len(NUMERIC_FEATURE_NAMES)
    if cand_count <= 0 or bin_path.stat().st_size != cand_count * n_feats * 4:
        return None

    actual_sha = compute_file_sha256(bin_path)
    if actual_sha != meta.get("features_sha256"):
        return None
    return meta


def _stream_first_seen_only(
    auth_path: Path,
    train_end_time: int,
    max_train_rows: int | None,
    logon_only: bool,
) -> tuple[FirstSeenEdgeBaseline, int, int]:
    model = FirstSeenEdgeBaseline(update_during_eval=True)
    rows_processed = 0
    candidates_count = 0
    time_validator = ChronologicalStreamValidator()

    for _, record in iter_auth(auth_path, max_lines=max_train_rows):
        time_validator.check(record.time, context="training baseline stream")
        if record.time >= train_end_time:
            break
        rows_processed += 1
        auth_ev = AuthEvent.from_record(record)
        model.seen_host_edges.add((auth_ev.src_computer, auth_ev.dst_computer))
        if logon_only and not auth_ev.is_logon:
            continue
        candidates_count += 1

    model.n_edges_at_train_end = len(model.seen_host_edges)
    model.is_fitted = True
    return model, rows_processed, candidates_count


def _stream_and_write_features(
    auth_path: Path,
    cache_dir: Path,
    train_end_time: int,
    max_train_rows: int | None,
    logon_only: bool,
    chunk_rows: int,
    build_first_seen: bool,
) -> tuple[dict[str, Any], FirstSeenEdgeBaseline | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "train_features.f32"
    tmp_bin_path = cache_dir / "train_features.f32.tmp"
    extractor_state_path = cache_dir / "extractor_train_state.pkl"
    meta_path = cache_dir / "train_features_meta.json"

    n_features = len(NUMERIC_FEATURE_NAMES)
    extractor = StreamingBehavioralExtractor()
    first_seen_model = FirstSeenEdgeBaseline(update_during_eval=True) if build_first_seen else None

    chunk_buf = np.empty((chunk_rows, n_features), dtype=np.float32)
    buf_idx = 0
    rows_processed = 0
    candidates_count = 0
    time_validator = ChronologicalStreamValidator()

    t_stream_start = time.perf_counter()
    with open(tmp_bin_path, "wb") as bin_f:
        for _, record in iter_auth(auth_path, max_lines=max_train_rows):
            time_validator.check(record.time, context="training baseline stream")
            if record.time >= train_end_time:
                break

            rows_processed += 1
            auth_ev = AuthEvent.from_record(record)

            if first_seen_model is not None:
                first_seen_model.seen_host_edges.add((auth_ev.src_computer, auth_ev.dst_computer))

            if logon_only and not auth_ev.is_logon:
                extractor.extract_and_update(auth_ev)
                continue

            feats = extractor.extract_and_update(auth_ev)
            chunk_buf[buf_idx] = feats.to_feature_vector()
            buf_idx += 1
            candidates_count += 1

            if buf_idx == chunk_rows:
                np.nan_to_num(chunk_buf, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)
                chunk_buf.tofile(bin_f)
                buf_idx = 0

        if buf_idx > 0:
            tail = chunk_buf[:buf_idx]
            np.nan_to_num(tail, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)
            tail.tofile(bin_f)

    streaming_duration = time.perf_counter() - t_stream_start
    tmp_bin_path.replace(bin_path)

    if candidates_count == 0:
        raise RuntimeError("No candidate events found in training partition!")

    expected_bytes = candidates_count * n_features * 4
    actual_bytes = bin_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Feature buffer size mismatch: expected {expected_bytes} bytes, got {actual_bytes}"
        )

    src_sig = _source_signature(auth_path)
    extractor.save_state(
        extractor_state_path,
        metadata={
            "source_signature": src_sig,
            "partition": "train",
            "train_end_time_seconds": train_end_time,
            "max_train_rows": max_train_rows,
            "logon_only": logon_only,
            "rows_processed": rows_processed,
            "candidate_rows": candidates_count,
        },
    )

    features_sha = compute_file_sha256(bin_path)
    extractor_sha = compute_file_sha256(extractor_state_path)

    meta = {
        "source_signature": src_sig,
        "dataset_path": str(auth_path),
        "train_end_time_seconds": train_end_time,
        "max_train_rows": max_train_rows,
        "logon_only": logon_only,
        "rows_processed": rows_processed,
        "candidate_rows": candidates_count,
        "feature_count": n_features,
        "feature_names": list(NUMERIC_FEATURE_NAMES),
        "dtype": "float32",
        "shape": [candidates_count, n_features],
        "features_path": str(bin_path),
        "features_bytes": actual_bytes,
        "features_sha256": features_sha,
        "extractor_state_path": str(extractor_state_path),
        "extractor_state_bytes": extractor_state_path.stat().st_size,
        "extractor_state_sha256": extractor_sha,
        "streaming_duration_seconds": round(streaming_duration, 2),
    }
    write_json_atomic(meta_path, meta)

    if first_seen_model is not None:
        first_seen_model.n_edges_at_train_end = len(first_seen_model.seen_host_edges)
        first_seen_model.is_fitted = True

    return meta, first_seen_model


def run_training_pipeline(
    auth_path: Path,
    output_dir: Path,
    max_train_rows: int | None = None,
    logon_only: bool = True,
    random_state: int = 42,
    model: str = "all",
    partition: str = "train",
    batch_size: int = 10_000,
    cache_dir: Path | None = None,
    force_rebuild_features: bool = False,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Execute memory-bounded baseline training strictly on the D4 Training Split [0, 691200)s."""
    if partition != "train":
        raise ValueError(
            f"Baseline training is strictly restricted to partition='train', got '{partition}'."
        )
    if model != "all" and model not in SUPPORTED_BASELINE_MODELS:
        raise ValueError(
            f"Unsupported model '{model}'. Expected 'all' or one of {SUPPORTED_BASELINE_MODELS}."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    output_dir.mkdir(parents=True, exist_ok=True)
    effective_cache_dir = cache_dir if cache_dir is not None else (output_dir / "cache")

    started_at_utc = utc_now_iso()
    t_start = time.perf_counter()
    train_end_time = D4_SPLIT_BOUNDARIES.train_end_time  # 691,200 seconds

    selected_models = (
        list(SUPPORTED_BASELINE_MODELS) if model == "all" else [model]
    )
    needs_tabular = any(m in ("isolation_forest", "one_class_svm") for m in selected_models)

    print(
        f"Baseline training: model={model}, partition=train, "
        f"source={auth_path}, cutoff t < {train_end_time}s"
    )

    model_reports: dict[str, Any] = {}
    artifact_checksums: dict[str, str] = {}
    feature_meta: dict[str, Any] | None = None
    first_seen_model: FirstSeenEdgeBaseline | None = None

    if not needs_tabular and selected_models == ["first_seen_edge"]:
        t_fs_start = time.perf_counter()
        first_seen_model, rows_processed, candidates_count = _stream_first_seen_only(
            auth_path=auth_path,
            train_end_time=train_end_time,
            max_train_rows=max_train_rows,
            logon_only=logon_only,
        )
        if candidates_count == 0:
            raise RuntimeError("No candidate events found in training partition!")
        streaming_duration = time.perf_counter() - t_fs_start
        first_seen_path = output_dir / "first_seen_edge.pkl"
        first_seen_model.save(first_seen_path)
        fs_sha = compute_file_sha256(first_seen_path)
        artifact_checksums["first_seen_edge.pkl"] = fs_sha
        model_reports["first_seen_edge"] = {
            "model_name": "FirstSeenEdge",
            "score_direction": first_seen_model.score_direction,
            "config": {"update_during_eval": first_seen_model.update_during_eval},
            "known_edges_count": first_seen_model.n_edges_at_train_end,
            "fit_time_seconds": round(streaming_duration, 2),
            "model_path": str(first_seen_path),
            "model_bytes": first_seen_path.stat().st_size,
            "model_sha256": fs_sha,
        }
        print(
            f"Saved First-Seen-Edge ({first_seen_model.n_edges_at_train_end:,} edges) "
            f"in {streaming_duration:.2f}s to {first_seen_path}"
        )
    else:
        if not force_rebuild_features:
            feature_meta = _load_valid_feature_cache(
                cache_dir=effective_cache_dir,
                auth_path=auth_path,
                train_end_time=train_end_time,
                max_train_rows=max_train_rows,
                logon_only=logon_only,
            )

        if feature_meta is not None:
            print(
                f"Reusing verified training feature memmap: {feature_meta['features_path']} "
                f"({feature_meta['candidate_rows']:,} rows, "
                f"sha256={feature_meta['features_sha256'][:12]}...)"
            )
            if "first_seen_edge" in selected_models:
                t_fs_start = time.perf_counter()
                first_seen_model, _, _ = _stream_first_seen_only(
                    auth_path=auth_path,
                    train_end_time=train_end_time,
                    max_train_rows=max_train_rows,
                    logon_only=logon_only,
                )
        else:
            feature_meta, first_seen_model = _stream_and_write_features(
                auth_path=auth_path,
                cache_dir=effective_cache_dir,
                train_end_time=train_end_time,
                max_train_rows=max_train_rows,
                logon_only=logon_only,
                chunk_rows=batch_size,
                build_first_seen=("first_seen_edge" in selected_models),
            )

        rows_processed = int(feature_meta["rows_processed"])
        candidates_count = int(feature_meta["candidate_rows"])
        streaming_duration = float(feature_meta["streaming_duration_seconds"])
        artifact_checksums["train_features.f32"] = str(feature_meta["features_sha256"])
        artifact_checksums["extractor_train_state.pkl"] = str(
            feature_meta["extractor_state_sha256"]
        )

        # Open read-only memmap of disk-backed features
        X_train = np.memmap(
            feature_meta["features_path"],
            dtype=np.float32,
            mode="r",
            shape=(candidates_count, len(NUMERIC_FEATURE_NAMES)),
        )
        print(
            f"Memmap feature matrix shape: {X_train.shape} "
            f"({feature_meta['features_bytes'] / (1024 * 1024):.2f} MB on disk)"
        )

        try:
            if "first_seen_edge" in selected_models and first_seen_model is not None:
                first_seen_path = output_dir / "first_seen_edge.pkl"
                first_seen_model.save(first_seen_path)
                fs_sha = compute_file_sha256(first_seen_path)
                artifact_checksums["first_seen_edge.pkl"] = fs_sha
                model_reports["first_seen_edge"] = {
                    "model_name": "FirstSeenEdge",
                    "score_direction": first_seen_model.score_direction,
                    "config": {"update_during_eval": first_seen_model.update_during_eval},
                    "known_edges_count": first_seen_model.n_edges_at_train_end,
                    "model_path": str(first_seen_path),
                    "model_bytes": first_seen_path.stat().st_size,
                    "model_sha256": fs_sha,
                }
                print(
                    f"Saved First-Seen-Edge ({first_seen_model.n_edges_at_train_end:,} edges) "
                    f"to {first_seen_path}"
                )

            if "isolation_forest" in selected_models:
                t_if_start = time.perf_counter()
                if_model = IsolationForestBaseline(
                    n_estimators=100,
                    contamination="auto",
                    max_samples="auto",
                    random_state=random_state,
                    n_jobs=n_jobs,
                )
                if_model.fit(X_train)
                if_fit_duration = time.perf_counter() - t_if_start
                if_path = output_dir / "isolation_forest.pkl"
                if_model.save(if_path)
                if_sha = compute_file_sha256(if_path)
                artifact_checksums["isolation_forest.pkl"] = if_sha
                model_reports["isolation_forest"] = {
                    "model_name": "IsolationForest",
                    "score_direction": if_model.score_direction,
                    "config": {
                        "n_estimators": if_model.n_estimators,
                        "contamination": if_model.contamination,
                        "max_samples": if_model.max_samples,
                        "random_state": if_model.random_state,
                        "n_jobs": n_jobs,
                    },
                    "n_estimators": if_model.n_estimators,
                    "n_train_samples": if_model.n_train_samples_,
                    "fit_time_seconds": round(if_fit_duration, 2),
                    "model_path": str(if_path),
                    "model_bytes": if_path.stat().st_size,
                    "model_sha256": if_sha,
                }
                print(
                    f"Fitted Isolation Forest ({if_model.n_train_samples_:,} rows) "
                    f"in {if_fit_duration:.2f}s. Saved to {if_path}"
                )

            if "one_class_svm" in selected_models:
                t_oc_start = time.perf_counter()
                oc_model = OneClassSVMBaseline(
                    kernel="rbf",
                    gamma="scale",
                    nu=0.05,
                    max_train_samples=min(20000, candidates_count),
                    random_state=random_state,
                )
                oc_model.fit(X_train)
                oc_fit_duration = time.perf_counter() - t_oc_start
                oc_path = output_dir / "one_class_svm.pkl"
                oc_model.save(oc_path)
                oc_sha = compute_file_sha256(oc_path)
                artifact_checksums["one_class_svm.pkl"] = oc_sha
                model_reports["one_class_svm"] = {
                    "model_name": "OneClassSVM",
                    "score_direction": oc_model.score_direction,
                    "config": {
                        "kernel": oc_model.kernel,
                        "gamma": oc_model.gamma,
                        "nu": oc_model.nu,
                        "max_train_samples": oc_model.max_train_samples,
                        "random_state": oc_model.random_state,
                        "sampling_strategy": oc_model.sampling_strategy_,
                    },
                    "actual_train_samples": oc_model.actual_train_samples_,
                    "total_candidates_seen": oc_model.total_candidates_seen_,
                    "sampling_strategy": oc_model.sampling_strategy_,
                    "n_support_vectors": int(oc_model.model.support_vectors_.shape[0]),
                    "fit_time_seconds": round(oc_fit_duration, 2),
                    "model_path": str(oc_path),
                    "model_bytes": oc_path.stat().st_size,
                    "model_sha256": oc_sha,
                }
                print(
                    f"Fitted One-Class SVM on {oc_model.actual_train_samples_:,} uniform-stride "
                    f"samples in {oc_fit_duration:.2f}s. Saved to {oc_path}"
                )
        finally:
            del X_train

    peak_ram_mb = get_peak_ram_mb()
    total_duration = time.perf_counter() - t_start
    throughput = float(rows_processed) / max(0.001, streaming_duration)
    finished_at_utc = utc_now_iso()

    report: dict[str, Any] = {
        "model_selector": model,
        "partition": "train",
        "d4_bounds": [D4_SPLIT_BOUNDARIES.train_start_time, train_end_time],
        "dataset_path": str(auth_path),
        "logon_only": logon_only,
        "max_train_rows": max_train_rows,
        "train_end_time_seconds": train_end_time,
        "rows_processed": rows_processed,
        "candidate_rows": candidates_count,
        "streaming_duration_seconds": round(streaming_duration, 2),
        "throughput_rows_per_second": round(throughput, 1),
        "feature_count": len(NUMERIC_FEATURE_NAMES),
        "feature_dtype": "float32",
        "features_sha256": feature_meta["features_sha256"] if feature_meta else None,
        "features_bytes": feature_meta["features_bytes"] if feature_meta else 0,
        "batch_size": batch_size,
        "random_seed": random_state,
        "software_versions": collect_software_versions(),
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "peak_ram_mb": round(peak_ram_mb, 2),
        "resource_telemetry": collect_resource_telemetry(),
        "disk_usage_bytes": get_path_size_bytes(output_dir),
        "total_duration_seconds": round(total_duration, 2),
        "artifact_checksums": artifact_checksums,
        "models": model_reports,
    }
    report["output_sha256"] = compute_json_sha256(report)

    if model == "all":
        report_path = output_dir / "training_report.json"
        write_json_atomic(report_path, report)
        print(f"Training report saved to {report_path}")
    else:
        single_path = output_dir / f"train_{model}_report.json"
        write_json_atomic(single_path, report)
        print(f"Training report saved to {single_path}")

    return report


def main() -> None:
    """CLI entrypoint for baseline training."""
    parser = argparse.ArgumentParser(description="Train GraphSentinel classical baselines.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["first_seen_edge", "isolation_forest", "one_class_svm", "all"],
        default="all",
        help="Baseline model to train independently or 'all'",
    )
    parser.add_argument(
        "--partition",
        type=str,
        choices=["train"],
        default="train",
        help="Chronological partition (strictly 'train' only)",
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to LANL auth.txt.gz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Output directory for serialized models and report",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for disk-backed training feature memmap and extractor state",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Chunk size (rows) for buffered disk feature writes",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Maximum training rows to process (for benchmarking / testing)",
    )
    parser.add_argument(
        "--all-orientations",
        action="store_true",
        help="Include all orientation events instead of LogOn-only",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Worker count for IsolationForest (1 avoids multi-process memmap duplication)",
    )
    parser.add_argument(
        "--force-rebuild-features",
        action="store_true",
        help="Ignore cached disk-backed training feature memmap and rebuild from auth stream",
    )
    args = parser.parse_args()

    run_training_pipeline(
        auth_path=args.auth_path,
        output_dir=args.output_dir,
        max_train_rows=args.max_train_rows,
        logon_only=not args.all_orientations,
        random_state=args.seed,
        model=args.model,
        partition=args.partition,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        force_rebuild_features=args.force_rebuild_features,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
