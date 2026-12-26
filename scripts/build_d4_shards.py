#!/usr/bin/env python3
"""CLI wrapper for building verified D4 binary LogOn event shards.

Invokes ``graphsentinel.training.stream_cache.build_d4_event_shards`` with
strict pre-flight validation, overwrite protection, and D4 upper-bound guards
while leaving the underlying streaming builder untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from graphsentinel.training.stream_cache import ShardBuildSummary, build_d4_event_shards
from graphsentinel.utils.chronological import TEST_END_TIME

_EXISTING_CACHE_MARKERS: tuple[str, ...] = (
    "vocab_manifest.json",
    "train_logon_d4.bin",
    "val_logon_d4.bin",
    "test_logon_d4.bin",
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser for D4 binary LogOn shard construction."""
    parser = argparse.ArgumentParser(
        description=(
            "Build verified lossless D4 binary LogOn shards from raw LANL auth telemetry."
        ),
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to raw LANL auth.txt or auth.txt.gz (default: data/raw/lanl/auth.txt.gz).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/processed/d4_logon_cache"),
        help="Target directory for .bin shards and vocab_manifest.json.",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=250_000,
        help="Buffered rows per partition before flushing to disk (default: 250000).",
    )
    parser.add_argument(
        "--max-time",
        type=int,
        default=TEST_END_TIME,
        help=(
            f"Exclusive upper timestamp bound in seconds (1..{TEST_END_TIME}; "
            f"default: {TEST_END_TIME})."
        ),
    )
    parser.add_argument(
        "--no-verify-source",
        action="store_true",
        help="Omit source file signature metadata from vocab_manifest.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing shard cache inside --cache-dir.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format ('text' or 'json'; default: text).",
    )
    return parser


def _summary_to_dict(summary: ShardBuildSummary) -> dict[str, Any]:
    return {
        "cache_dir": str(summary.cache_dir),
        "manifest_path": str(summary.manifest_path),
        "split_counts": {k: int(v) for k, v in summary.split_counts.items()},
        "total_users": int(summary.total_users),
        "total_hosts": int(summary.total_hosts),
        "train_vocab_users": int(summary.train_vocab_users),
        "train_vocab_hosts": int(summary.train_vocab_hosts),
        "val_vocab_users": int(summary.val_vocab_users),
        "val_vocab_hosts": int(summary.val_vocab_hosts),
        "build_elapsed_sec": float(summary.build_elapsed_sec),
        "peak_rss_mb": float(summary.peak_rss_mb),
        "split_sha256": {k: str(v) for k, v in summary.split_sha256.items()},
        "labels_used": False,
        "max_time_capped_to_d4_window": True,
    }


def _preflight_validate(args: argparse.Namespace) -> None:
    if int(args.chunk_rows) <= 0:
        raise ValueError(f"--chunk-rows must be positive, got {args.chunk_rows}.")
    max_t = int(args.max_time)
    if max_t <= 0 or max_t > TEST_END_TIME:
        raise ValueError(
            f"--max-time must be in 1..{TEST_END_TIME} (D4 window), got {max_t}."
        )
    if not args.auth_path.exists():
        raise FileNotFoundError(f"Authentication source not found: '{args.auth_path}'.")
    if args.auth_path.is_dir():
        raise ValueError(f"--auth-path must be a file, got directory: '{args.auth_path}'.")
    if args.cache_dir.exists() and not args.cache_dir.is_dir():
        raise ValueError(
            f"--cache-dir must be a directory path, got existing file: '{args.cache_dir}'."
        )
    if args.cache_dir.exists() and not args.overwrite:
        existing = [
            name for name in _EXISTING_CACHE_MARKERS if (args.cache_dir / name).exists()
        ]
        if existing:
            raise FileExistsError(
                f"Existing D4 shard artifact(s) found in '{args.cache_dir}': {existing}. "
                "Pass --overwrite to rebuild atomically."
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute D4 binary shard construction with safe pre-flight checks."""
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    try:
        _preflight_validate(args)
    except ValueError as exc:
        print(f"Error (usage): {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, FileExistsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        summary = build_d4_event_shards(
            auth_path=args.auth_path,
            cache_dir=args.cache_dir,
            chunk_rows=int(args.chunk_rows),
            max_time=int(args.max_time),
            verify_source=not bool(args.no_verify_source),
        )
    except Exception as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    payload = _summary_to_dict(summary)
    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print("D4 Binary LogOn Shard Build Complete")
        print(f"  Cache Dir     : {payload['cache_dir']}")
        print(f"  Manifest      : {payload['manifest_path']}")
        print(f"  Split Counts  : {payload['split_counts']}")
        print(
            f"  Vocabulary    : users={payload['total_users']} "
            f"(train={payload['train_vocab_users']}, val={payload['val_vocab_users']}), "
            f"hosts={payload['total_hosts']} "
            f"(train={payload['train_vocab_hosts']}, val={payload['val_vocab_hosts']})"
        )
        print(
            f"  Elapsed / RSS : {payload['build_elapsed_sec']:.2f}s | "
            f"{payload['peak_rss_mb']} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
