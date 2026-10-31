"""Telemetry data validation CLI for GraphSentinel.

Executes streaming parsers across LANL raw telemetry streams (auth, flows, proc, dns),
evaluates schema and data integrity, calculates throughput and categorical distributions,
and exports comprehensive validation reports to JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project src directory is importable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ValidationReport  # noqa: E402
from graphsentinel.ingestion.lanl.auth import iter_auth  # noqa: E402
from graphsentinel.ingestion.lanl.dns import iter_dns  # noqa: E402
from graphsentinel.ingestion.lanl.flows import iter_flows  # noqa: E402
from graphsentinel.ingestion.lanl.proc import iter_proc  # noqa: E402


def validate_source(
    source: str,
    data_dir: Path,
    max_lines: int | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate a single telemetry stream and output summary and JSON report."""
    source_filename = f"{source}.txt.gz"
    filepath = data_dir / source_filename

    if not filepath.exists():
        # Fall back to uncompressed if available
        uncompressed = data_dir / f"{source}.txt"
        if uncompressed.exists():
            filepath = uncompressed
        else:
            raise FileNotFoundError(f"Telemetry file not found: {filepath}")

    report = ValidationReport()

    print(f"\n{'=' * 70}")
    print(f"Validating Source: {source.upper()} ({filepath.name})")
    if max_lines is not None:
        print(f"Sample Limit: {max_lines:,} lines")
    print(f"{'=' * 70}")

    start_time = time.perf_counter()

    if source == "auth":
        for _ in iter_auth(filepath, report=report, max_lines=max_lines):
            pass
    elif source == "flows":
        for _ in iter_flows(filepath, report=report, max_lines=max_lines):
            pass
    elif source == "proc":
        for _ in iter_proc(filepath, report=report, max_lines=max_lines):
            pass
    elif source == "dns":
        for _ in iter_dns(filepath, report=report, max_lines=max_lines):
            pass
    else:
        raise ValueError(f"Unknown source: {source}")

    elapsed = time.perf_counter() - start_time
    throughput = (report.lines_read / elapsed) if elapsed > 0 else 0.0
    parse_rate = (report.parsed / report.lines_read * 100.0) if report.lines_read > 0 else 0.0

    print(f"Lines Read:        {report.lines_read:,}")
    print(f"Valid Records:     {report.parsed:,}")
    print(f"Invalid Records:   {report.invalid:,}")
    print(f"Parse Rate:        {parse_rate:.4f}%")
    print(f"Elapsed Time:      {elapsed:.2f} seconds")
    print(f"Throughput:        {throughput:,.0f} lines/sec")

    if report.min_time is not None and report.max_time is not None:
        min_d = report.min_time / 86400.0
        max_d = report.max_time / 86400.0
        span_s = report.max_time - report.min_time
        span_d = span_s / 86400.0
        print(
            f"Time Range:        {report.min_time:,}s to {report.max_time:,}s "
            f"({min_d:.4f} to {max_d:.4f} dataset-relative days)"
        )
        print(f"Time Span:         {span_s:,}s ({span_d:.4f} dataset-relative days)")
    else:
        print("Time Range:        N/A (no valid records)")

    sorted_str = f"{report.is_time_sorted} (out-of-order count: {report.out_of_order_count:,})"
    print(f"Time Sorted:       {sorted_str}")

    if report.reasons:
        print("\nFailure Reasons Breakdown:")
        for reason, count in sorted(report.reasons.items()):
            print(f"  - {reason}: {count:,}")
        for reason, examples in report.examples_per_reason.items():
            print(f"\n  Sample failures for '{reason}':")
            for ex in examples[:3]:
                print(f"    Line {ex['line_no']}: {ex['raw']}")
    else:
        print("Failure Reasons:   None (all read lines conformed to schema)")

    if report.categorical:
        print("\nCategorical Distributions:")
        for cat_name, tracker in sorted(report.categorical.items()):
            ovf_str = " (OVERFLOW: >200 distinct values)" if tracker.overflow else ""
            print(f"  - {cat_name} (distinct: {len(tracker.counts)}{ovf_str}):")
            for val, cnt in tracker.counts.most_common(10):
                pct = (cnt / report.parsed * 100.0) if report.parsed > 0 else 0.0
                print(f"      {val}: {cnt:,} ({pct:.2f}%)")

    # Serialize to JSON
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dict = report.to_dict()
    report_dict["source"] = source
    report_dict["file"] = str(filepath)
    report_dict["elapsed_seconds"] = elapsed
    report_dict["throughput_lines_per_sec"] = throughput

    json_path = out_dir / f"{source}_validation_report.json"
    json_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
    print(f"\nSaved report JSON to: {json_path}")

    return report_dict


def main() -> None:
    """Parse CLI arguments and execute telemetry stream validation."""
    parser = argparse.ArgumentParser(
        description="Stream and validate LANL raw telemetry streams (auth, flows, proc, dns)."
    )
    parser.add_argument(
        "--source",
        choices=["auth", "flows", "proc", "dns", "all"],
        default="all",
        help="Telemetry stream to validate (default: all)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/lanl"),
        help="Directory containing raw LANL dataset files (default: data/raw/lanl)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Maximum lines to process per source (default: all lines)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/validation"),
        help="Directory to write validation report JSON files (default: artifacts/validation)",
    )

    args = parser.parse_args()

    sources = ["auth", "flows", "proc", "dns"] if args.source == "all" else [args.source]

    print("Starting GraphSentinel Telemetry Validation")
    print(f"Data Directory:  {args.data_dir.resolve()}")
    print(f"Output Directory:{args.out_dir.resolve()}")
    print(f"Target Sources:  {', '.join(sources)}")

    for src in sources:
        validate_source(
            source=src,
            data_dir=args.data_dir,
            max_lines=args.max_lines,
            out_dir=args.out_dir,
        )

    print("\nValidation completed successfully for all requested sources.")


if __name__ == "__main__":
    main()
