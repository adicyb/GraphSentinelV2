"""Streaming behavioral feature engineering pipeline for GraphSentinel.

Extracts historical user-host behavioral profiles, authentication dynamics,
and tabular baseline features from normalized security events without temporal lookahead.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from graphsentinel.features.behavioral import (
    NUMERIC_FEATURE_NAMES,
    StreamingBehavioralExtractor,
)
from graphsentinel.ingestion.lanl.auth import iter_auth
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    ChronologicalStreamValidator,
    get_split_partition,
)


def run_feature_extraction(
    auth_path: Path,
    output_path: Path,
    max_rows: int | None = None,
    logon_only: bool = True,
) -> dict[str, float | int | str]:
    """Extract causal behavioral features from streaming authentication telemetry."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    extractor = StreamingBehavioralExtractor()
    multimodal_end = D4_SPLIT_BOUNDARIES.test_end_time  # 1,296,000s

    rows_read = 0
    features_written = 0
    partition_counts: dict[str, int] = {"TRAIN": 0, "VAL": 0, "TEST": 0, "OUTSIDE_WINDOW": 0}

    print(f"Extracting features from {auth_path} to {output_path}...")
    time_validator = ChronologicalStreamValidator()

    with open(output_path, "w", encoding="utf-8") as out_f:
        for _, record in iter_auth(auth_path, max_lines=max_rows):
            time_validator.check(record.time, context="feature extraction stream")
            if record.time >= multimodal_end:
                break

            rows_read += 1
            auth_ev = AuthEvent.from_record(record)
            part = get_split_partition(auth_ev.time)

            if logon_only and not auth_ev.is_logon:
                # Update state to preserve background activity profiles
                extractor.extract_and_update(auth_ev)
                continue

            # Extract causal features strictly prior to updating state
            feats = extractor.extract_and_update(auth_ev)
            partition_counts[part.name] += 1
            features_written += 1

            record_dict = feats.to_dict()
            record_dict["split"] = part.name
            out_f.write(json.dumps(record_dict) + "\n")

    duration = time.perf_counter() - t_start
    throughput = float(rows_read) / max(0.001, duration)
    peak_ram_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    print(
        f"Completed: read {rows_read:,} rows, wrote {features_written:,} feature records "
        f"in {duration:.2f}s ({throughput:,.1f} rows/s). Peak RAM: {peak_ram_mb:.1f} MB."
    )

    summary = {
        "rows_read": rows_read,
        "features_written": features_written,
        "feature_count": len(NUMERIC_FEATURE_NAMES),
        "duration_seconds": round(duration, 2),
        "throughput_rows_per_second": round(throughput, 1),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "partition_counts": partition_counts,
    }
    return summary


def main() -> None:
    """CLI entrypoint for feature engineering."""
    parser = argparse.ArgumentParser(description="Extract causal behavioral features.")
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to LANL auth.txt.gz",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/interim/behavioral_features.jsonl"),
        help="Path to output feature file",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum raw rows to process (for benchmarking / testing)",
    )
    parser.add_argument(
        "--all-orientations",
        action="store_true",
        help="Include all orientation events instead of LogOn-only",
    )
    args = parser.parse_args()

    run_feature_extraction(
        auth_path=args.auth_path,
        output_path=args.output_path,
        max_rows=args.max_rows,
        logon_only=not args.all_orientations,
    )


if __name__ == "__main__":
    main()
