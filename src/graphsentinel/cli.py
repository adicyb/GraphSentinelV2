"""Command-line interface entry points for GraphSentinel Phase 7.2.

Exposes the additive Phase 7.1 inference and alert pipeline cleanly through
five standard-library ``argparse`` subcommands without duplicating scoring,
temporal tracking, or alert-ranking logic:

- ``validate``: verify checkpoint schema, architecture, weights, and standardizer.
- ``score``: execute label-free causal scoring over eligible auth telemetry.
- ``replay``: execute chronological replay with optional state restore/save.
- ``alerts``: inspect, validate, filter (top-K), and export alert JSONL files.
- ``status``: display checkpoint provenance and operational inference metadata.
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import pickle
import sys
import tempfile
import warnings
import webbrowser
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME, time_to_day

if TYPE_CHECKING:
    from graphsentinel.detection.inference import CheckpointPredictor

EXIT_OK: Final[int] = 0
EXIT_INTERNAL: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_NOT_FOUND: Final[int] = 3
EXIT_INTEGRITY: Final[int] = 4
EXIT_TEST_BOUNDARY: Final[int] = 5
EXIT_DEVICE: Final[int] = 6

ALLOWED_ALERT_KS: Final[tuple[int, ...]] = (50, 100, 500, 1000)


class _CLIError(Exception):
    """Base error carrying a stable CLI exit code."""

    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)


class _CLIUsageError(_CLIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, EXIT_USAGE)


class _CLIMissingError(_CLIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, EXIT_NOT_FOUND)


class _CLIIntegrityError(_CLIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, EXIT_INTEGRITY)


class _CLITestBoundaryError(_CLIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, EXIT_TEST_BOUNDARY)


class _CLIDeviceError(_CLIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, EXIT_DEVICE)


def _classify_exception(exc: BaseException) -> int:
    """Map runtime exceptions deterministically to documented Phase 7.2 exit codes."""
    if isinstance(exc, _CLIError):
        return exc.exit_code
    if isinstance(exc, FileNotFoundError):
        return EXIT_NOT_FOUND
    if isinstance(exc, IsADirectoryError):
        return EXIT_USAGE
    if isinstance(exc, json.JSONDecodeError):
        return EXIT_INTEGRITY
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOENT:
            return EXIT_NOT_FOUND
        return EXIT_INTERNAL
    if isinstance(
        exc,
        (
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            LookupError,
            EOFError,
            pickle.UnpicklingError,
        ),
    ):
        msg = str(exc).lower()
        if any(
            tok in msg
            for tok in (
                "test partition",
                "test-period",
                "d4 test",
                "split='test'",
                'split="test"',
            )
        ):
            return EXIT_TEST_BOUNDARY
        if "not found" in msg:
            return EXIT_NOT_FOUND
        return EXIT_INTEGRITY
    return EXIT_INTERNAL


def _resolve_device(device_arg: str | None) -> str:
    """Resolve execution device cleanly; fail explicitly if requested CUDA is unavailable."""
    raw = (device_arg or "auto").strip().lower()
    if raw == "cpu":
        return "cpu"
    if raw == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise _CLIDeviceError(
                "Requested --device cuda, but CUDA is unavailable on this host. "
                "Use '--device cpu' or '--device auto'."
            )
        return "cuda"
    if raw.startswith("cuda:"):
        idx_str = raw.split(":", 1)[1]
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise _CLIUsageError(f"Invalid CUDA device specifier '{device_arg}'.") from exc
        import torch

        if not torch.cuda.is_available():
            raise _CLIDeviceError(
                f"Requested --device {device_arg}, but CUDA is unavailable on this host."
            )
        count = torch.cuda.device_count()
        if idx < 0 or idx >= count:
            raise _CLIDeviceError(
                f"Requested --device {device_arg} is out of range (available GPUs: {count})."
            )
        return f"cuda:{idx}"
    raise _CLIUsageError(
        f"Unsupported --device '{device_arg}'; expected 'auto', 'cpu', 'cuda', or 'cuda:<idx>'."
    )


def _require_existing_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise _CLIMissingError(f"{label} not found: '{path}'.")
    if path.is_dir():
        raise _CLIUsageError(f"{label} must be a file, got directory: '{path}'.")
    return path


def _require_existing_dir(path: Path, label: str) -> Path:
    if not path.exists():
        raise _CLIMissingError(f"{label} not found: '{path}'.")
    if not path.is_dir():
        raise _CLIUsageError(f"{label} must be a directory, got file: '{path}'.")
    return path


def _preflight_output_paths(
    targets: Sequence[tuple[str, Path | None]],
    *,
    overwrite: bool,
) -> None:
    """Validate all output paths before opening telemetry streams or loading models."""
    seen: dict[Path, str] = {}
    for flag_name, path in targets:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in seen:
            raise _CLIUsageError(
                f"Duplicate output target: {flag_name} conflicts with {seen[resolved]} at '{path}'."
            )
        seen[resolved] = flag_name
        if path.exists():
            if path.is_dir():
                raise _CLIUsageError(
                    f"Output target for {flag_name} is an existing directory: '{path}'."
                )
            if not overwrite:
                raise _CLIUsageError(
                    f"Refusing to overwrite existing output file '{path}' for {flag_name}; "
                    "pass --overwrite to replace."
                )


def _validate_non_test_split(split_val: str, flag_name: str) -> str:
    norm = split_val.strip().lower()
    if norm == "test":
        raise _CLITestBoundaryError(
            f"Test partition split ('{flag_name} test') is prohibited in Phase 7.2 "
            f"[{TEST_START_TIME}, {TEST_END_TIME})."
        )
    if norm not in ("train", "val", "validation"):
        raise _CLIUsageError(
            f"Unsupported {flag_name}='{split_val}'; expected 'train' or 'val'."
        )
    return "val" if norm == "validation" else norm


def _validate_time_window(
    min_time: int | None,
    max_time: int | None,
    *,
    prefix_mode: bool = False,
) -> None:
    if min_time is not None and min_time < 0:
        raise _CLIUsageError(f"Minimum time cannot be negative, got {min_time}.")
    from graphsentinel.detection.inference import (
        _validate_event_not_in_test,
        _validate_no_test_partition_bounds,
    )

    if max_time is not None:
        _validate_no_test_partition_bounds(min_time, max_time)
    elif min_time is not None:
        _validate_event_not_in_test(min_time)
        if prefix_mode and min_time >= TEST_START_TIME:
            raise _CLITestBoundaryError(
                f"Prefix history min_time={min_time} must precede TEST_START_TIME "
                f"({TEST_START_TIME})."
            )


def _atomic_write_jsonl(output_path: Path, records: Sequence[dict[str, Any]]) -> Path:
    """Atomically serialize JSONL records to disk using same-filesystem temp + replace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
        try:
            dir_fd = os.open(str(output_path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _emit_output(payload: dict[str, Any], fmt: str, text_lines: Sequence[str]) -> None:
    if fmt == "json":
        print(json.dumps(payload, indent=2))
    else:
        for line in text_lines:
            print(line)


def _resolve_run_outputs(
    args: argparse.Namespace,
    *,
    is_replay: bool,
) -> tuple[Path | None, Path | None, Path | None]:
    out_dir: Path | None = args.output_dir
    if out_dir is not None:
        if out_dir.exists() and not out_dir.is_dir():
            raise _CLIUsageError(f"--output-dir '{out_dir}' exists and is not a directory.")
        out_jsonl = (
            args.output_jsonl
            if args.output_jsonl is not None
            else out_dir / f"alerts_top{int(args.output_k)}.jsonl"
        )
        out_metrics = (
            args.output_metrics
            if args.output_metrics is not None
            else out_dir / "inference_metrics.json"
        )
    else:
        out_jsonl = args.output_jsonl
        out_metrics = args.output_metrics
    save_state = args.save_end_graph_state if is_replay else None
    return out_jsonl, out_metrics, save_state


def _cmd_validate(args: argparse.Namespace, fmt: str) -> int:
    _require_existing_file(args.checkpoint, "--checkpoint")
    if args.config is not None:
        _require_existing_file(args.config, "--config")
    if args.standardizer_path is not None:
        _require_existing_file(args.standardizer_path, "--standardizer-path")

    device_str = _resolve_device(args.device)
    from graphsentinel.detection.inference import CheckpointPredictor

    predictor = CheckpointPredictor.from_checkpoint(
        args.checkpoint,
        config_path=args.config,
        standardizer_path=args.standardizer_path,
        device=device_str,
        strict_d4_standardizer=not args.no_strict_d4_standardizer,
        allow_embedded_standardizer=bool(args.allow_embedded_standardizer),
    )

    cfg = predictor.config
    ckpt = predictor.checkpoint
    payload: dict[str, Any] = {
        "command": "validate",
        "valid": True,
        "checkpoint_path": str(predictor.checkpoint_path),
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "checkpoint_schema_version": ckpt.schema_version,
        "checkpoint_epoch": int(ckpt.epoch),
        "global_step": int(ckpt.global_step),
        "model_architecture": predictor.model_architecture,
        "model_class": predictor.model_name,
        "fanout": list(cfg.fanout),
        "hidden_dim": int(cfg.hidden_dim),
        "num_layers": int(cfg.num_layers),
        "standardizer_loaded": predictor.standardizer is not None,
        "standardizer_path": (
            str(predictor.standardizer_path) if predictor.standardizer_path is not None else None
        ),
        "standardizer_sha256": predictor.standardizer_sha256,
        "standardizer_train_end_time": (
            float(predictor.standardizer.train_end_time)
            if predictor.standardizer is not None
            else None
        ),
        "device": str(predictor.device),
        "labels_used": False,
        "detection_metrics_computed": False,
    }
    std_desc = "loaded" if payload["standardizer_loaded"] else "none"
    if payload["standardizer_loaded"]:
        std_sha = payload["standardizer_sha256"] or "embedded"
        std_end = payload["standardizer_train_end_time"]
        std_desc += f" (sha256={std_sha}, train_end_time={std_end})"

    text_lines = [
        "Checkpoint Validation: VALID",
        f"  Checkpoint      : {payload['checkpoint_path']}",
        f"  SHA-256         : {payload['checkpoint_sha256']}",
        (
            f"  Schema / Epoch  : v{payload['checkpoint_schema_version']} / "
            f"epoch {payload['checkpoint_epoch']} (step {payload['global_step']})"
        ),
        (
            f"  Architecture    : {payload['model_architecture']} ({payload['model_class']}, "
            f"hidden={payload['hidden_dim']}, layers={payload['num_layers']}, "
            f"fanout={payload['fanout']})"
        ),
        f"  Standardizer    : {std_desc}",
        f"  Device          : {payload['device']}",
    ]
    _emit_output(payload, fmt, text_lines)
    return EXIT_OK


def _run_score_or_replay(args: argparse.Namespace, fmt: str, *, is_replay: bool) -> int:
    cmd_name = "replay" if is_replay else "score"

    # 1. Preflight CLI flags and output targets BEFORE loading weights or opening streams.
    out_jsonl, out_metrics, save_state = _resolve_run_outputs(args, is_replay=is_replay)
    _preflight_output_paths(
        [
            ("--output-jsonl", out_jsonl),
            ("--output-metrics", out_metrics),
            ("--save-end-graph-state", save_state),
        ],
        overwrite=bool(args.overwrite),
    )

    if args.input is None and args.stream_cache_dir is None:
        raise _CLIUsageError("Either --input or --stream-cache-dir must be provided.")
    if args.input is not None and args.stream_cache_dir is not None:
        raise _CLIUsageError("--input and --stream-cache-dir are mutually exclusive.")
    if args.initial_graph_state is not None and args.prefix_history is not None:
        raise _CLIUsageError(
            "--initial-graph-state and --prefix-history are mutually exclusive; "
            "prefix history replay is kept distinct from initial graph-state restoration."
        )

    if args.batch_size <= 0:
        raise _CLIUsageError(f"--batch-size must be positive, got {args.batch_size}.")
    e_subbatch_target = None if args.no_subbatch_split else int(args.e_subbatch_target)
    if e_subbatch_target is not None and e_subbatch_target <= 0:
        raise _CLIUsageError(f"--e-subbatch-target must be positive, got {e_subbatch_target}.")
    if args.max_events is not None and int(args.max_events) < 0:
        raise _CLIUsageError(f"--max-events must be non-negative, got {args.max_events}.")

    budgets = tuple(sorted({int(b) for b in args.budgets}))
    if not budgets or any(b <= 0 for b in budgets):
        raise _CLIUsageError(f"--budgets must contain positive integers, got {args.budgets}.")
    output_k = int(args.output_k)
    if output_k <= 0 or output_k > max(budgets):
        raise _CLIUsageError(
            f"--output-k={output_k} must be in [1, max(budgets)={max(budgets)}]."
        )

    # 2. Enforce Test-partition protections upfront (before parsing/scoring any data).
    split_norm: str | None = None
    if args.stream_cache_dir is not None:
        split_norm = _validate_non_test_split(args.split, "--split")
    prefix_split_norm = _validate_non_test_split(args.prefix_split, "--prefix-split")

    _validate_time_window(args.min_time, args.max_time, prefix_mode=False)
    if args.prefix_history is not None:
        _validate_time_window(args.prefix_min_time, args.prefix_max_time, prefix_mode=True)

    device_str = _resolve_device(args.device)

    # 3. Validate existence of all input artifacts before execution.
    _require_existing_file(args.checkpoint, "--checkpoint")
    if args.config is not None:
        _require_existing_file(args.config, "--config")
    if args.standardizer_path is not None:
        _require_existing_file(args.standardizer_path, "--standardizer-path")

    from graphsentinel.detection.inference import CheckpointPredictor, TemporalInferenceEngine
    from graphsentinel.training.checkpoint import atomic_torch_save
    from graphsentinel.training.stream_cache import BinaryEventBatchIterator

    pre_restored_tracker = None
    if args.initial_graph_state is not None:
        _require_existing_file(args.initial_graph_state, "--initial-graph-state")
        pre_restored_tracker = TemporalInferenceEngine.restore_tracker(
            initial_graph_state=args.initial_graph_state
        )

    prefix_source: Any = None
    if args.prefix_history is not None:
        if not args.prefix_history.exists():
            raise _CLIMissingError(f"--prefix-history not found: '{args.prefix_history}'.")
        if args.prefix_history.is_dir():
            prefix_source = BinaryEventBatchIterator(
                args.prefix_history,
                split=prefix_split_norm,
                verify_checksum=True,
            )
        else:
            prefix_source = args.prefix_history

    if args.input is not None:
        _require_existing_file(args.input, "--input")
        event_source: Any = args.input
    else:
        assert args.stream_cache_dir is not None and split_norm is not None
        _require_existing_dir(args.stream_cache_dir, "--stream-cache-dir")
        event_source = BinaryEventBatchIterator(
            args.stream_cache_dir,
            split=split_norm,
            verify_checksum=True,
        )

    # 4. Load model predictor and execute Phase 7.1 TemporalInferenceEngine cleanly.
    predictor = CheckpointPredictor.from_checkpoint(
        args.checkpoint,
        config_path=args.config,
        standardizer_path=args.standardizer_path,
        device=device_str,
        strict_d4_standardizer=not args.no_strict_d4_standardizer,
        allow_embedded_standardizer=bool(args.allow_embedded_standardizer),
    )
    engine = TemporalInferenceEngine(
        predictor,
        batch_size=int(args.batch_size),
        e_subbatch_target=e_subbatch_target,
        seed=args.seed,
    )

    result = engine.run(
        event_source,
        initial_graph_state=pre_restored_tracker,
        prefix_history_source=prefix_source,
        prefix_min_time=int(args.prefix_min_time),
        prefix_max_time=args.prefix_max_time,
        freeze_after_prefix=bool(args.freeze_after_prefix),
        min_time=args.min_time,
        max_time=args.max_time,
        max_events=args.max_events,
        budgets_per_day=budgets,
        output_jsonl_path=out_jsonl,
        output_k=output_k,
        output_metrics_path=out_metrics,
    )

    saved_state_path: Path | None = None
    if save_state is not None:
        saved_state_path = atomic_torch_save(result.tracker.to_state_dict(), save_state)

    m = result.metrics
    payload: dict[str, Any] = {
        "command": cmd_name,
        "status": "completed",
        "test_partition_protected": True,
        "labels_used": False,
        "detection_metrics_computed": False,
        "metrics": m.to_dict(),
        "output_jsonl_path": str(result.jsonl_path) if result.jsonl_path is not None else None,
        "output_metrics_path": (
            str(result.metrics_path) if result.metrics_path is not None else None
        ),
        "saved_end_graph_state": str(saved_state_path) if saved_state_path is not None else None,
    }
    text_lines = [
        f"GraphSentinel {cmd_name.capitalize()} Completed",
        (
            f"  Model / Epoch   : {m.model_architecture} "
            f"(epoch {m.checkpoint_epoch}, schema v{m.checkpoint_schema_version})"
        ),
        f"  Device          : {m.device}",
        (
            f"  Scored Events   : {m.scored_events} / eligible={m.eligible_logon_events} "
            f"(skipped_non_logon={m.skipped_non_logon_events}, "
            f"rejected={m.rejected_or_invalid_events})"
        ),
        (
            f"  Timestamps      : {m.timestamps_committed} committed | "
            f"midpoint_splits={m.midpoint_subbatch_splits}"
        ),
        (
            f"  Daily Alerts    : retained={m.retained_alerts}, "
            f"evicted={m.evicted_low_score_events}, days={sorted(m.daily_alert_counts.keys())}"
        ),
        (
            f"  Runtime / Mem   : {m.duration_seconds:.3f}s "
            f"({m.throughput_events_per_sec:.1f} ev/s) | "
            f"peak_rss={m.peak_rss_mb:.2f} MiB | peak_gpu={m.peak_gpu_memory_mb:.2f} MiB"
        ),
    ]
    if result.jsonl_path is not None:
        text_lines.append(f"  Alerts JSONL    : {result.jsonl_path}")
    if result.metrics_path is not None:
        text_lines.append(f"  Metrics JSON    : {result.metrics_path}")
    if saved_state_path is not None:
        text_lines.append(f"  Saved GraphState: {saved_state_path}")
    _emit_output(payload, fmt, text_lines)
    return EXIT_OK


def _validate_alert_record(rec: Any, line_no: int) -> dict[str, Any]:
    if not isinstance(rec, dict):
        raise _CLIIntegrityError(
            f"Malformed alert JSONL at line {line_no}: expected JSON object."
        )
    req_str = ("src_user", "dst_user", "src_computer", "dst_computer", "event_id")
    for field_name in req_str:
        val = rec.get(field_name)
        if not isinstance(val, str) or not val:
            raise _CLIIntegrityError(
                f"Malformed alert JSONL at line {line_no}: missing/invalid '{field_name}'."
            )

    for int_field in ("time", "day_index", "rank"):
        val = rec.get(int_field)
        if isinstance(val, bool) or not isinstance(val, int):
            raise _CLIIntegrityError(
                f"Malformed alert JSONL at line {line_no}: '{int_field}' must be integer."
            )
    if rec["time"] < 0 or rec["day_index"] < 0 or rec["rank"] <= 0:
        raise _CLIIntegrityError(
            f"Malformed alert JSONL at line {line_no}: invalid time/day_index/rank bounds."
        )
    if rec["day_index"] != time_to_day(rec["time"]):
        raise _CLIIntegrityError(
            f"Malformed alert JSONL at line {line_no}: day_index={rec['day_index']} "
            f"inconsistent with time={rec['time']}."
        )
    if TEST_START_TIME <= rec["time"] < TEST_END_TIME:
        raise _CLITestBoundaryError(
            f"Test partition protection triggered in alert JSONL at line {line_no}: "
            f"timestamp time={rec['time']} falls inside protected D4 Test interval "
            f"[{TEST_START_TIME}, {TEST_END_TIME})."
        )

    for score_field in ("compatibility_score", "anomaly_score"):
        sv = rec.get(score_field)
        if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)):
            raise _CLIIntegrityError(
                f"Malformed alert JSONL at line {line_no}: non-finite '{score_field}'."
            )
    compat = float(rec["compatibility_score"])
    anom = float(rec["anomaly_score"])
    if abs(anom + compat) > 1e-4:
        raise _CLIIntegrityError(
            f"Malformed alert JSONL at line {line_no}: anomaly_score ({anom}) != "
            f"-compatibility_score ({-compat})."
        )
    return rec


def _alert_sort_key6(rec: dict[str, Any]) -> tuple[float, int, str, str, str, str]:
    """Return canonical 6-field deterministic Phase 7.1 comparator tuple."""
    return (
        -float(rec["anomaly_score"]),
        int(rec["time"]),
        str(rec["src_user"]),
        str(rec["src_computer"]),
        str(rec["dst_computer"]),
        str(rec["event_id"]),
    )


def _read_and_validate_alert_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and validate alert JSONL records in their original file order."""
    records: list[dict[str, Any]] = []
    current_day: int | None = None
    expected_rank = 1
    prev_key: tuple[float, int, str, str, str, str] | None = None
    prev_seq: int | None = None

    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise _CLIIntegrityError(
                    f"Malformed JSON in alert file '{path}' at line {line_no}: {exc.msg}"
                ) from exc

            rec = _validate_alert_record(parsed, line_no)
            day = int(rec["day_index"])
            rank = int(rec["rank"])
            cur_key = _alert_sort_key6(rec)
            cur_seq = rec.get("stream_seq")
            if cur_seq is not None and (isinstance(cur_seq, bool) or not isinstance(cur_seq, int)):
                raise _CLIIntegrityError(
                    f"Malformed alert JSONL at line {line_no}: 'stream_seq' must be integer."
                )

            if current_day is None or day > current_day:
                current_day = day
                expected_rank = 1
                prev_key = None
                prev_seq = None
            elif day < current_day:
                raise _CLIIntegrityError(
                    f"Invalid alert ordering in '{path}' at line {line_no}: "
                    f"day_index={day} appears after day_index={current_day} "
                    "(alerts must be grouped in ascending daily order)."
                )

            if rank != expected_rank:
                raise _CLIIntegrityError(
                    f"Invalid daily rank in '{path}' at line {line_no} (day {day}): "
                    f"expected contiguous rank {expected_rank}, found {rank}."
                )

            if prev_key is not None:
                if cur_key < prev_key:
                    raise _CLIIntegrityError(
                        f"Invalid alert ordering in '{path}' at line {line_no} (day {day}): "
                        "violates descending anomaly_score or canonical 6-field tie-break order."
                    )
                if (
                    cur_key == prev_key
                    and prev_seq is not None
                    and cur_seq is not None
                    and int(cur_seq) < int(prev_seq)
                ):
                    raise _CLIIntegrityError(
                        f"Invalid stream_seq tie order in '{path}' at line {line_no} "
                        f"(day {day}): stream_seq={cur_seq} < previous={prev_seq}."
                    )

            expected_rank += 1
            prev_key = cur_key
            prev_seq = int(cur_seq) if cur_seq is not None else None
            records.append(rec)

    return records


def _cmd_alerts(args: argparse.Namespace, fmt: str) -> int:
    _require_existing_file(args.input, "--input")
    if args.limit_display < 0:
        raise _CLIUsageError(f"--limit-display must be non-negative, got {args.limit_display}.")
    if args.day is not None and args.day < 0:
        raise _CLIUsageError(f"--day must be non-negative, got {args.day}.")
    if args.export is not None:
        _preflight_output_paths([("--export", args.export)], overwrite=bool(args.overwrite))

    records = _read_and_validate_alert_jsonl(args.input)

    k_filter: int | None = int(args.k) if args.k is not None else None
    day_filter: int | None = int(args.day) if args.day is not None else None

    filtered: list[dict[str, Any]] = []
    per_day_counts: dict[int, int] = defaultdict(int)
    per_day_min_score: dict[int, float] = {}
    per_day_max_score: dict[int, float] = {}

    for rec in records:
        d = int(rec["day_index"])
        r = int(rec["rank"])
        if day_filter is not None and d != day_filter:
            continue
        if k_filter is not None and r > k_filter:
            continue
        filtered.append(rec)
        per_day_counts[d] += 1
        sc = float(rec["anomaly_score"])
        per_day_min_score[d] = sc if d not in per_day_min_score else min(per_day_min_score[d], sc)
        per_day_max_score[d] = sc if d not in per_day_max_score else max(per_day_max_score[d], sc)

    export_path: Path | None = None
    if args.export is not None:
        export_path = _atomic_write_jsonl(args.export, filtered)

    daily_summary = {
        str(d): {
            "count": per_day_counts[d],
            "min_anomaly_score": round(per_day_min_score[d], 6),
            "max_anomaly_score": round(per_day_max_score[d], 6),
        }
        for d in sorted(per_day_counts)
    }

    payload: dict[str, Any] = {
        "command": "alerts",
        "source_path": str(args.input),
        "source_records_total": len(records),
        "filtered_records_total": len(filtered),
        "k_filter": k_filter,
        "day_filter": day_filter,
        "daily_summary": daily_summary,
        "export_path": str(export_path) if export_path is not None else None,
        "sensitive_fields_redacted": args.limit_display == 0,
        "labels_used": False,
        "detection_metrics_computed": False,
    }
    if args.limit_display > 0:
        payload["displayed_alerts"] = filtered[: int(args.limit_display)]

    text_lines = [
        "Alert JSONL Inspection Summary",
        f"  Source Path     : {args.input}",
        f"  Records Matched : {len(filtered)} / {len(records)} (k={k_filter}, day={day_filter})",
    ]
    for d_str, info in daily_summary.items():
        text_lines.append(
            f"  Day {d_str:>3}         : count={info['count']}, "
            f"anomaly_range=[{info['min_anomaly_score']:.6f}, {info['max_anomaly_score']:.6f}]"
        )
    if args.limit_display > 0:
        for rec in filtered[: int(args.limit_display)]:
            text_lines.append(
                f"    day={rec['day_index']} rank={rec['rank']} t={rec['time']} "
                f"anom={rec['anomaly_score']:.6f} user={rec['src_user']} "
                f"{rec['src_computer']}->{rec['dst_computer']} id={rec['event_id']}"
            )
    else:
        text_lines.append(
            "  Entity Fields   : omitted by default (pass --limit-display N to inspect)"
        )
    if export_path is not None:
        text_lines.append(f"  Exported JSONL  : {export_path}")
    _emit_output(payload, fmt, text_lines)
    return EXIT_OK


def _cmd_status(args: argparse.Namespace, fmt: str) -> int:
    if (
        args.checkpoint is None
        and args.standardizer_path is None
        and args.metrics_json is None
        and args.alerts_jsonl is None
        and args.run_dir is None
    ):
        raise _CLIUsageError(
            "Provide at least one of --checkpoint, --standardizer-path, "
            "--metrics-json, --alerts-jsonl, or --run-dir."
        )

    from graphsentinel.utils.provenance import compute_file_sha256

    metrics_path: Path | None = args.metrics_json
    alerts_path: Path | None = args.alerts_jsonl

    if args.run_dir is not None:
        _require_existing_dir(args.run_dir, "--run-dir")
        if metrics_path is None:
            cand_m = args.run_dir / "inference_metrics.json"
            if cand_m.exists():
                metrics_path = cand_m
        if alerts_path is None:
            cands = sorted(args.run_dir.glob("alerts_top*.jsonl"))
            if cands:
                alerts_path = cands[-1]

    ckpt_info: dict[str, Any] | None = None
    if args.checkpoint is not None:
        _require_existing_file(args.checkpoint, "--checkpoint")
        from graphsentinel.training.checkpoint import CheckpointManager
        from graphsentinel.training.config import TrainingConfig

        mgr = CheckpointManager(checkpoint_dir=args.checkpoint.parent)
        ckpt = mgr.load(args.checkpoint, map_location="cpu")
        cfg = TrainingConfig.from_dict(dict(ckpt.config))
        ckpt_info = {
            "path": str(args.checkpoint),
            "sha256": compute_file_sha256(args.checkpoint),
            "schema_version": ckpt.schema_version,
            "model_architecture": ckpt.model_architecture,
            "epoch": int(ckpt.epoch),
            "global_step": int(ckpt.global_step),
            "fanout": list(cfg.fanout),
            "hidden_dim": int(cfg.hidden_dim),
            "num_layers": int(cfg.num_layers),
            "stored_training_best_metric_name": ckpt.best_metric_name,
            "stored_training_best_metric_value": float(ckpt.best_metric_value),
            "has_standardizer_provenance": ckpt.standardizer_provenance is not None,
        }

    std_info: dict[str, Any] | None = None
    if args.standardizer_path is not None:
        _require_existing_file(args.standardizer_path, "--standardizer-path")
        from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer

        std = EdgeFeatureStandardizer.load(args.standardizer_path)
        if not std.is_fitted:
            raise _CLIIntegrityError(
                f"EdgeFeatureStandardizer at '{args.standardizer_path}' is not fitted."
            )
        std_info = {
            "path": str(args.standardizer_path),
            "sha256": compute_file_sha256(args.standardizer_path),
            "train_end_time": float(std.train_end_time),
            "is_fitted": bool(std.is_fitted),
        }

    metrics_info: dict[str, Any] | None = None
    if metrics_path is not None:
        _require_existing_file(metrics_path, "--metrics-json")
        raw_m = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(raw_m, dict) or not isinstance(raw_m.get("metrics"), dict):
            raise _CLIIntegrityError(
                f"Malformed inference metrics JSON at '{metrics_path}': missing 'metrics' object."
            )
        metrics_info = {
            "path": str(metrics_path),
            "phase": raw_m.get("phase"),
            "finished_at_utc": raw_m.get("finished_at_utc"),
            "labels_used": bool(raw_m.get("labels_used", False)),
            "test_partition_protected": bool(raw_m.get("test_partition_protected", False)),
            "budgets_per_day": raw_m.get("budgets_per_day"),
            "output_k": raw_m.get("output_k"),
            "operational_metrics": raw_m["metrics"],
        }

    alerts_info: dict[str, Any] | None = None
    if alerts_path is not None:
        _require_existing_file(alerts_path, "--alerts-jsonl")
        alert_records = _read_and_validate_alert_jsonl(alerts_path)
        days_seen = sorted({int(rec["day_index"]) for rec in alert_records})
        alerts_info = {
            "path": str(alerts_path),
            "sha256": compute_file_sha256(alerts_path),
            "alert_count": len(alert_records),
            "days": days_seen,
        }

    payload: dict[str, Any] = {
        "command": "status",
        "checkpoint": ckpt_info,
        "standardizer": std_info,
        "inference_metrics": metrics_info,
        "alerts_file": alerts_info,
        "labels_used": False,
        "detection_metrics_computed": False,
        "disclaimer": (
            "Operational telemetry and checkpoint provenance only; does not evaluate or "
            "claim Recall@K, MRR, or detection accuracy."
        ),
    }

    text_lines = ["GraphSentinel Status & Provenance"]
    if ckpt_info is not None:
        text_lines.extend(
            [
                f"  Checkpoint      : {ckpt_info['path']}",
                f"  SHA-256         : {ckpt_info['sha256']}",
                (
                    f"  Schema / Epoch  : v{ckpt_info['schema_version']} / "
                    f"epoch {ckpt_info['epoch']} ({ckpt_info['model_architecture']})"
                ),
                (
                    f"  Stored Selection: {ckpt_info['stored_training_best_metric_name']}="
                    f"{ckpt_info['stored_training_best_metric_value']} "
                    "(checkpoint training metadata only)"
                ),
            ]
        )
    if std_info is not None:
        text_lines.append(
            f"  Standardizer    : {std_info['path']} "
            f"(sha256={std_info['sha256']}, train_end_time={std_info['train_end_time']})"
        )
    if metrics_info is not None:
        op = metrics_info["operational_metrics"]
        text_lines.extend(
            [
                (
                    f"  Metrics JSON    : {metrics_info['path']} "
                    f"(finished={metrics_info['finished_at_utc']})"
                ),
                (
                    f"  Operational Run : scored={op.get('scored_events')}, "
                    f"retained={op.get('retained_alerts')}, "
                    f"throughput={op.get('throughput_events_per_sec')} ev/s, "
                    f"labels_used={metrics_info['labels_used']}"
                ),
            ]
        )
    if alerts_info is not None:
        text_lines.append(
            f"  Alerts JSONL    : {alerts_info['path']} "
            f"(count={alerts_info['alert_count']}, days={alerts_info['days']}, "
            f"sha256={alerts_info['sha256']})"
        )
    text_lines.append(f"  Notice          : {payload['disclaimer']}")
    _emit_output(payload, fmt, text_lines)
    return EXIT_OK


def _add_inference_arguments(parser: argparse.ArgumentParser, *, is_replay: bool) -> None:
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained GNN checkpoint.")
    parser.add_argument("--input", type=Path, default=None, help="Raw LANL auth.txt / .txt.gz.")
    parser.add_argument(
        "--stream-cache-dir",
        type=Path,
        default=None,
        help="Verified binary LogOn shard directory.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help=(
            "Non-Test shard split when using --stream-cache-dir "
            "('train' or 'val'; 'test' blocked)."
        ),
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    parser.add_argument(
        "--standardizer-path",
        type=Path,
        default=None,
        help="External EdgeFeatureStandardizer artifact.",
    )
    parser.add_argument(
        "--allow-embedded-standardizer",
        action="store_true",
        help="Use embedded checkpoint standardizer buffers if external file is omitted.",
    )
    parser.add_argument(
        "--no-strict-d4-standardizer",
        action="store_true",
        help="Opt out of frozen D4 train_end_time=691200.0 check (synthetic tests only).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device ('auto', 'cpu', 'cuda', or 'cuda:<idx>').",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Timestamp batch size.")
    parser.add_argument(
        "--e-subbatch-target",
        type=int,
        default=90_000,
        help="Midpoint subbatch edge target.",
    )
    parser.add_argument(
        "--no-subbatch-split",
        action="store_true",
        help="Disable midpoint subbatch splitting.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional sampler RNG seed.")
    parser.add_argument("--min-time", type=int, default=None, help="Inclusive start time (s).")
    parser.add_argument("--max-time", type=int, default=None, help="Exclusive end time (s).")
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Timestamp-atomic upper bound on processed events.",
    )
    parser.add_argument(
        "--initial-graph-state",
        type=Path,
        default=None,
        help="Pre-Test serialized TemporalGraphTracker state (.pt).",
    )
    parser.add_argument(
        "--prefix-history",
        type=Path,
        default=None,
        help="Pre-inference chronological prefix file or cache dir (distinct from initial state).",
    )
    parser.add_argument(
        "--prefix-split",
        type=str,
        default="train",
        help="Split when --prefix-history points to binary cache ('train' or 'val').",
    )
    parser.add_argument("--prefix-min-time", type=int, default=0, help="Prefix start time (s).")
    parser.add_argument(
        "--prefix-max-time", type=int, default=None, help="Prefix exclusive end time (s)."
    )
    parser.add_argument(
        "--freeze-after-prefix",
        action="store_true",
        help="Freeze training vocabulary after prefix replay.",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=list(ALLOWED_ALERT_KS),
        help="Per-day alert budgets retained in TopKAlertBuffer.",
    )
    parser.add_argument(
        "--output-k",
        type=int,
        default=1000,
        choices=list(ALLOWED_ALERT_KS),
        help="Daily top-K budget exported to --output-jsonl.",
    )
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Output alerts JSONL path.")
    parser.add_argument(
        "--output-metrics", type=Path, default=None, help="Output metrics JSON path."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for default alerts_top<K>.jsonl and inference_metrics.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing output files.",
    )
    if is_replay:
        parser.add_argument(
            "--save-end-graph-state",
            type=Path,
            default=None,
            help="Atomically save end-of-replay TemporalGraphTracker state (.pt).",
        )


def _cmd_explain(args: argparse.Namespace, fmt: str) -> int:
    _preflight_output_paths(
        [("--output-json", args.output_json), ("--output-jsonl", args.output_jsonl)],
        overwrite=bool(args.overwrite),
    )

    if args.input is not None and args.stream_cache_dir is not None:
        raise _CLIUsageError("Pass at most one of --input or --stream-cache-dir, not both.")
    if args.max_hops not in (1, 2):
        raise _CLIUsageError(f"--max-hops must be 1 or 2, got {args.max_hops}.")
    if args.history_window is not None and args.history_window < 0:
        raise _CLIUsageError(
            f"--history-window must be non-negative, got {args.history_window}."
        )
    if args.max_subgraph_edges < 0:
        raise _CLIUsageError(
            f"--max-subgraph-edges must be non-negative, got {args.max_subgraph_edges}."
        )
    if args.top is not None and args.top < 1:
        raise _CLIUsageError(f"--top must be >= 1, got {args.top}.")
    if args.chain_window < 0:
        raise _CLIUsageError(
            f"--chain-window must be non-negative, got {args.chain_window}."
        )
    if args.min_chain_len < 2:
        raise _CLIUsageError(f"--min-chain-len must be >= 2, got {args.min_chain_len}.")
    if args.replay_batch_size < 1:
        raise _CLIUsageError(
            f"--replay-batch-size must be >= 1, got {args.replay_batch_size}."
        )

    split_norm = _validate_non_test_split(args.split, "--split")
    _validate_time_window(args.min_time, args.max_time, prefix_mode=False)

    device_str: str | None = None
    if args.checkpoint is not None or str(args.device).strip().lower() != "auto":
        device_str = _resolve_device(args.device)

    _require_existing_file(args.alerts_jsonl, "--alerts-jsonl")
    records = _read_and_validate_alert_jsonl(args.alerts_jsonl)

    from graphsentinel.detection.inference import CheckpointPredictor
    from graphsentinel.explainability.explainer import AlertExplainer
    from graphsentinel.training.stream_cache import BinaryEventBatchIterator

    predictor: CheckpointPredictor | None = None
    if args.checkpoint is not None:
        _require_existing_file(args.checkpoint, "--checkpoint")
        if args.config is not None:
            _require_existing_file(args.config, "--config")
        if args.standardizer_path is not None:
            _require_existing_file(args.standardizer_path, "--standardizer-path")
        assert device_str is not None
        predictor = CheckpointPredictor.from_checkpoint(
            args.checkpoint,
            config_path=args.config,
            standardizer_path=args.standardizer_path,
            device=device_str,
            strict_d4_standardizer=not args.no_strict_d4_standardizer,
            allow_embedded_standardizer=bool(args.allow_embedded_standardizer),
        )

    init_state: Path | None = None
    if args.initial_graph_state is not None:
        init_state = _require_existing_file(args.initial_graph_state, "--initial-graph-state")

    replay_src: Any = None
    if args.input is not None:
        replay_src = _require_existing_file(args.input, "--input")
    elif args.stream_cache_dir is not None:
        _require_existing_dir(args.stream_cache_dir, "--stream-cache-dir")
        replay_src = BinaryEventBatchIterator(
            args.stream_cache_dir,
            split=split_norm,
            verify_checksum=True,
        )

    explainer = AlertExplainer(predictor=predictor, seed=args.seed)
    bundle = explainer.explain(
        records,
        alerts_jsonl_path=args.alerts_jsonl,
        initial_graph_state=init_state,
        replay_source=replay_src,
        replay_min_time=args.min_time,
        replay_max_time=args.max_time,
        replay_batch_size=int(args.replay_batch_size),
        event_id=args.event_id,
        day=args.day,
        k=args.k,
        top=args.top,
        history_window_seconds=args.history_window,
        max_hops=int(args.max_hops),
        max_subgraph_edges=int(args.max_subgraph_edges),
        layer_idx=int(args.attention_layer),
        max_attention_edges_per_relation=int(args.max_attention_edges),
        exact_sampling_context=bool(args.exact_sampling_context),
        chain_window_seconds=int(args.chain_window),
        min_chain_len=int(args.min_chain_len),
    )

    if args.output_json is not None:
        bundle.export_json(args.output_json)
    if args.output_jsonl is not None:
        bundle.export_jsonl(args.output_jsonl)

    if fmt == "json":
        print(json.dumps(bundle.to_dict(), indent=2))
    else:
        summary_lines = [bundle.format_text().rstrip()]
        if args.output_json is not None:
            summary_lines.append(f"Exported JSON   : {args.output_json}")
        if args.output_jsonl is not None:
            summary_lines.append(f"Exported JSONL  : {args.output_jsonl}")
        print("\n".join(summary_lines))
    return EXIT_OK


def _cmd_dashboard(args: argparse.Namespace, fmt: str) -> int:
    from graphsentinel.dashboard import (
        MAX_PAGE_SIZE,
        DashboardError,
        DashboardIntegrityError,
        DashboardMissingError,
        DashboardServer,
        DashboardTestBoundaryError,
        DashboardUsageError,
        load_dashboard_store,
        validate_bind_host,
    )

    if args.port < 0 or args.port > 65535:
        raise _CLIUsageError(f"--port must be in range 0..65535, got {args.port}.")
    if args.page_size < 1 or args.page_size > MAX_PAGE_SIZE:
        raise _CLIUsageError(
            f"--page-size must be in range 1..{MAX_PAGE_SIZE}, got {args.page_size}."
        )

    try:
        bound_host = validate_bind_host(
            args.host, allow_nonlocal_bind=bool(args.allow_nonlocal_bind)
        )
        store = load_dashboard_store(
            alerts_jsonl=args.alerts_jsonl,
            explanations_json=args.explanations_json,
            explanations_jsonl=args.explanations_jsonl,
            metrics_json=args.metrics_json,
            run_dir=args.run_dir,
        )
    except DashboardUsageError as exc:
        raise _CLIUsageError(str(exc)) from exc
    except DashboardMissingError as exc:
        raise _CLIMissingError(str(exc)) from exc
    except DashboardIntegrityError as exc:
        raise _CLIIntegrityError(str(exc)) from exc
    except DashboardTestBoundaryError as exc:
        raise _CLITestBoundaryError(str(exc)) from exc
    except DashboardError as exc:
        raise _CLIError(str(exc), EXIT_INTERNAL) from exc

    overview = store.get_overview()
    summary_payload: dict[str, Any] = {
        "command": "dashboard",
        "check_only": bool(args.check_only),
        "host": bound_host,
        "port": int(args.port),
        "allow_nonlocal_bind": bool(args.allow_nonlocal_bind),
        "page_size": int(args.page_size),
        "read_only": True,
        "labels_used": False,
        "test_partition_protected": True,
        "is_empty": overview.is_empty,
        "mode": overview.mode,
        "total_alerts": overview.total_alerts,
        "day_count": overview.day_count,
        "coverage_badge": overview.provenance.coverage_badge,
        "artifacts": [
            {
                "artifact_type": a.artifact_type,
                "path": a.path,
                "sha256": a.sha256,
                "record_count": a.record_count,
            }
            for a in overview.provenance.artifacts
        ],
    }

    if args.check_only:
        text_lines = [
            "GraphSentinel Dashboard Pre-Flight Check",
            f"  Bind Target    : http://{bound_host}:{int(args.port)}",
            f"  Mode / Status  : {overview.mode} (empty={overview.is_empty})",
            f"  Loaded Alerts  : {overview.total_alerts} across {overview.day_count} day(s)",
            f"  Coverage Badge : {overview.provenance.coverage_badge}",
            f"  Artifacts      : {len(overview.provenance.artifacts)}",
            "  Safeguards     : read_only=True, labels_used=False, test_protected=True",
        ]
        _emit_output(summary_payload, fmt, text_lines)
        return EXIT_OK

    try:
        server = DashboardServer(
            store,
            host=bound_host,
            port=int(args.port),
            default_page_size=int(args.page_size),
            allow_nonlocal_bind=bool(args.allow_nonlocal_bind),
        )
    except DashboardUsageError as exc:
        raise _CLIUsageError(str(exc)) from exc
    except OSError as exc:
        raise _CLIError(
            f"Failed to bind dashboard HTTP server on {bound_host}:{int(args.port)}: {exc}. "
            "Use --port <port> (or --port 0 for an ephemeral port) to select a free port.",
            EXIT_INTERNAL,
        ) from exc

    if fmt == "json":
        summary_payload["port"] = server.port
        summary_payload["url"] = server.url
        print(json.dumps(summary_payload, indent=2), flush=True)
    else:
        print("GraphSentinel Analyst Dashboard (Phase 7.4)", flush=True)
        print(f"  Listening URL  : {server.url}", flush=True)
        print(
            f"  Mode / Alerts  : {overview.mode} ({overview.total_alerts} alerts, "
            f"{overview.day_count} day(s))",
            flush=True,
        )
        print(f"  Coverage Badge : {overview.provenance.coverage_badge}", flush=True)
        print(
            "  Safeguards     : READ-ONLY · labels_used=False · Test [1036800, 1296000) blocked",
            flush=True,
        )
        if not args.allow_nonlocal_bind:
            print("  Host Policy    : loopback-only (127.0.0.1 default)", flush=True)
        else:
            print(
                f"  WARNING        : non-local host binding enabled ({server.host})",
                flush=True,
            )
        print("  Press Ctrl+C to stop.", flush=True)

    if bool(getattr(args, "open_browser", False)):
        try:
            opened = webbrowser.open(server.url, new=2)
            if not opened and fmt == "text":
                print(
                    f"  Notice         : Browser auto-open returned False; "
                    f"open {server.url} manually.",
                    flush=True,
                )
        except Exception as exc:
            if fmt == "text":
                print(
                    f"  Notice         : Headless/browser open skipped ({exc}); "
                    f"open {server.url} manually.",
                    flush=True,
                )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build top-level GraphSentinel CLI parser with Phase 7.2 / 7.3 subcommands."""
    parser = argparse.ArgumentParser(
        prog="graphsentinel",
        description="GraphSentinel label-free causal GNN inference and chronological replay CLI.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Console output format ('text' or 'json').",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_val = subparsers.add_parser(
        "validate",
        help="Validate checkpoint compatibility, standardizer integrity, and device.",
    )
    p_val.add_argument("--checkpoint", type=Path, required=True, help="Trained GNN checkpoint.")
    p_val.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    p_val.add_argument(
        "--standardizer-path",
        type=Path,
        default=None,
        help="External EdgeFeatureStandardizer artifact.",
    )
    p_val.add_argument(
        "--allow-embedded-standardizer",
        action="store_true",
        help="Use embedded checkpoint standardizer buffers if external file is omitted.",
    )
    p_val.add_argument(
        "--no-strict-d4-standardizer",
        action="store_true",
        help="Opt out of frozen D4 train_end_time=691200.0 check (synthetic tests only).",
    )
    p_val.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device ('auto', 'cpu', 'cuda', or 'cuda:<idx>').",
    )

    p_score = subparsers.add_parser(
        "score",
        help="Run label-free causal GNN scoring over eligible authentication events.",
    )
    _add_inference_arguments(p_score, is_replay=False)

    p_replay = subparsers.add_parser(
        "replay",
        help="Replay authentication stream chronologically using TemporalInferenceEngine.",
    )
    _add_inference_arguments(p_replay, is_replay=True)

    p_alerts = subparsers.add_parser(
        "alerts",
        help="Inspect, validate, filter (top-K), and export existing alert JSONL files.",
    )
    p_alerts.add_argument("--input", type=Path, required=True, help="Input alert JSONL path.")
    p_alerts.add_argument(
        "--k",
        type=int,
        default=None,
        choices=list(ALLOWED_ALERT_KS),
        help="Filter alerts to daily rank <= K (allowed: 50, 100, 500, 1000).",
    )
    p_alerts.add_argument("--day", type=int, default=None, help="Filter to a single day_index.")
    p_alerts.add_argument(
        "--export", type=Path, default=None, help="Atomic JSONL export path for filtered alerts."
    )
    p_alerts.add_argument(
        "--overwrite", action="store_true", help="Allow replacing existing --export file."
    )
    p_alerts.add_argument(
        "--limit-display",
        type=int,
        default=0,
        help="Explicitly display up to N alert records (default: 0 omits entity fields).",
    )

    p_status = subparsers.add_parser(
        "status",
        help="Display checkpoint provenance and operational run metadata.",
    )
    p_status.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path (.pt).")
    p_status.add_argument(
        "--standardizer-path", type=Path, default=None, help="Standardizer path (.pt)."
    )
    p_status.add_argument(
        "--metrics-json", type=Path, default=None, help="Inference metrics JSON path."
    )
    p_status.add_argument(
        "--alerts-jsonl", type=Path, default=None, help="Alerts JSONL path to summarize."
    )
    p_status.add_argument(
        "--run-dir", type=Path, default=None, help="Directory holding inference outputs."
    )

    p_explain = subparsers.add_parser(
        "explain",
        help=(
            "Generate causal pre-alert explanations, GATv2 attention, "
            "ATT&CK candidates, and correlative chains."
        ),
    )
    p_explain.add_argument(
        "--alerts-jsonl",
        type=Path,
        required=True,
        help="Input validated Phase 7.1 alert JSONL path.",
    )
    p_explain.add_argument(
        "--event-id",
        type=str,
        default=None,
        help="Explain one specific alert event_id.",
    )
    p_explain.add_argument(
        "--day",
        type=int,
        default=None,
        help="Filter alerts to a single day_index before selection.",
    )
    p_explain.add_argument(
        "--k",
        type=int,
        default=None,
        choices=list(ALLOWED_ALERT_KS),
        help="Restrict alerts to daily rank <= K (allowed: 50, 100, 500, 1000).",
    )
    p_explain.add_argument(
        "--top",
        type=int,
        default=None,
        help="Explain at most top N selected alerts by anomaly score.",
    )
    p_explain.add_argument(
        "--initial-graph-state",
        type=Path,
        default=None,
        help="Optional pre-alert TemporalGraphTracker serialized state (.pt).",
    )
    p_explain.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional raw chronological auth.txt / .txt.gz for bounded pre-alert replay.",
    )
    p_explain.add_argument(
        "--stream-cache-dir",
        type=Path,
        default=None,
        help="Optional binary LogOn shard directory for bounded pre-alert replay.",
    )
    p_explain.add_argument(
        "--split",
        type=str,
        default="val",
        help="Non-Test shard split for --stream-cache-dir ('train' or 'val'; 'test' blocked).",
    )
    p_explain.add_argument(
        "--min-time", type=int, default=None, help="Inclusive replay start time (s)."
    )
    p_explain.add_argument(
        "--max-time", type=int, default=None, help="Exclusive replay end time (s)."
    )
    p_explain.add_argument(
        "--replay-batch-size", type=int, default=128, help="Replay timestamp batch size."
    )
    p_explain.add_argument(
        "--history-window",
        type=int,
        default=None,
        help="Optional causal lookback window in seconds (t' in [t_alert - window, t_alert)).",
    )
    p_explain.add_argument(
        "--max-hops",
        type=int,
        default=1,
        choices=[1, 2],
        help="Causal subgraph neighborhood depth (1 or 2).",
    )
    p_explain.add_argument(
        "--max-subgraph-edges",
        type=int,
        default=50,
        help="Maximum historical edges retained per alert subgraph.",
    )
    p_explain.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained GNN checkpoint for model score check and GATv2 attention.",
    )
    p_explain.add_argument(
        "--config", type=Path, default=None, help="Optional YAML config override."
    )
    p_explain.add_argument(
        "--standardizer-path",
        type=Path,
        default=None,
        help="External EdgeFeatureStandardizer artifact.",
    )
    p_explain.add_argument(
        "--allow-embedded-standardizer",
        action="store_true",
        help="Use embedded checkpoint standardizer buffers if external file is omitted.",
    )
    p_explain.add_argument(
        "--no-strict-d4-standardizer",
        action="store_true",
        help="Opt out of frozen D4 train_end_time=691200.0 check (synthetic tests only).",
    )
    p_explain.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device ('auto', 'cpu', 'cuda', or 'cuda:<idx>').",
    )
    p_explain.add_argument("--seed", type=int, default=None, help="Optional neighbor-sampler seed.")
    p_explain.add_argument(
        "--attention-layer",
        type=int,
        default=1,
        choices=[0, 1],
        help="GATv2 message-passing layer index for attention extraction (0 or 1).",
    )
    p_explain.add_argument(
        "--max-attention-edges",
        type=int,
        default=10,
        help="Maximum attention-weighted incoming edges reported per target-relation group.",
    )
    p_explain.add_argument(
        "--exact-sampling-context",
        action="store_true",
        help=(
            "[DEPRECATED] No-op compatibility flag; Phase 7.1 InferenceAlert omits batch "
            "sampling context so original parity remains not_verified."
        ),
    )
    p_explain.add_argument(
        "--chain-window",
        type=int,
        default=3600,
        help="Chronological correlation window (seconds) for attack-chain linking.",
    )
    p_explain.add_argument(
        "--min-chain-len",
        type=int,
        default=2,
        help="Minimum alert count to emit a correlative attack chain (>= 2).",
    )
    p_explain.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Atomic JSON bundle export path.",
    )
    p_explain.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Atomic per-alert explanation JSONL export path.",
    )
    p_explain.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing --output-json / --output-jsonl files.",
    )

    p_dash = subparsers.add_parser(
        "dashboard",
        help="Launch the local read-only SOC analyst dashboard HTTP server.",
    )
    p_dash.add_argument(
        "--explanations-json",
        type=Path,
        default=None,
        help="Optional Phase 7.3 explanations JSON bundle.",
    )
    p_dash.add_argument(
        "--explanations-jsonl",
        type=Path,
        default=None,
        help="Optional Phase 7.3 per-alert explanations JSONL.",
    )
    p_dash.add_argument(
        "--alerts-jsonl",
        type=Path,
        default=None,
        help="Optional ranked alerts JSONL file.",
    )
    p_dash.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional operational inference metrics JSON file.",
    )
    p_dash.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional run directory to auto-discover alerts/explanations/metrics.",
    )
    p_dash.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="HTTP bind host (default: 127.0.0.1 loopback-only).",
    )
    p_dash.add_argument(
        "--port",
        type=int,
        default=8765,
        help="HTTP listen port (default: 8765; 0 picks an ephemeral port).",
    )
    p_dash.add_argument(
        "--page-size",
        type=int,
        default=25,
        help="Default Alert Explorer page size (1..200, default: 25).",
    )
    p_dash.add_argument(
        "--allow-nonlocal-bind",
        action="store_true",
        help="Explicitly allow binding --host to a non-loopback address.",
    )
    p_dash.add_argument(
        "--check-only",
        action="store_true",
        help="Validate artifacts and configuration, emit summary, and exit without serving.",
    )
    p_dash.add_argument(
        "--open-browser",
        action="store_true",
        default=False,
        help="Attempt to open the dashboard URL in a local browser (ignored with --check-only).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning stable Phase 7.2 / 7.3 process exit codes."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE
        return EXIT_OK if code == 0 else EXIT_USAGE

    with warnings.catch_warnings():
        # PyTorch >= 2.15 warns inside torch.jit._script when PyG 2.8.x imports
        # SelectOutput = torch.jit.script(SelectOutput). Scope suppression strictly to
        # that third-party module/message for CLI execution without hiding any other warnings.
        warnings.filterwarnings(
            "ignore",
            message=r"^`torch\.jit\.script` is deprecated\..*",
            category=FutureWarning,
            module=r"^torch\.jit\._script$",
        )
        try:
            if args.subcommand == "validate":
                return _cmd_validate(args, args.format)
            if args.subcommand == "score":
                return _run_score_or_replay(args, args.format, is_replay=False)
            if args.subcommand == "replay":
                return _run_score_or_replay(args, args.format, is_replay=True)
            if args.subcommand == "alerts":
                return _cmd_alerts(args, args.format)
            if args.subcommand == "status":
                return _cmd_status(args, args.format)
            if args.subcommand == "explain":
                return _cmd_explain(args, args.format)
            if args.subcommand == "dashboard":
                return _cmd_dashboard(args, args.format)
            raise _CLIUsageError(f"Unsupported subcommand: {args.subcommand}")
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                print("Interrupted.", file=sys.stderr)
                return EXIT_INTERNAL
            exit_code = _classify_exception(exc)
            print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
            return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

