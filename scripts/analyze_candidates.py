"""CLI script to analyze authentication candidate pools and track edge novelty.

Streams authentication telemetry up to the specified end time, computing per-day
candidate pool counts, distinct entity sets, edge novelty under host-pair and user-host
definitions, user class breakdowns, and Red Team source host activity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project src directory is importable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.evaluation.candidate_analysis import (  # noqa: E402
    generate_markdown_report,
    run_candidate_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Factual analysis of authentication candidate pools and edge novelty."
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to authentication events file (default: data/raw/lanl/auth.txt.gz)",
    )
    parser.add_argument(
        "--redteam-path",
        type=Path,
        default=Path("data/raw/lanl/redteam.txt.gz"),
        help="Path to Red Team ground truth file (default: data/raw/lanl/redteam.txt.gz)",
    )
    parser.add_argument(
        "--end-time",
        type=int,
        default=1296000,
        help="Exclusive upper bound on auth timestamp in seconds (default: 1296000)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Optional upper bound on auth lines scanned (default: None)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/analysis/candidates.json"),
        help="Path to output JSON summary (default: artifacts/analysis/candidates.json)",
    )
    parser.add_argument(
        "--doc-out",
        type=Path,
        default=Path("local/reports/Candidate_Analysis.md"),
        help=(
            "Optional path to output formatted Markdown report "
            "(default: local/reports/Candidate_Analysis.md)"
        ),
    )

    args = parser.parse_args()

    print("=" * 78)
    print("GraphSentinel: Authentication Candidate Pools & Edge Novelty Analysis")
    print(f"Auth Source:    {args.auth_path}")
    print(f"Red Team File:  {args.redteam_path}")
    print(f"End Time:       {args.end_time:,} s ({args.end_time / 86400:.1f} days)")
    if args.max_lines is not None:
        print(f"Max Lines:      {args.max_lines:,}")
    print("=" * 78)

    result = run_candidate_analysis(
        auth_path=args.auth_path,
        redteam_path=args.redteam_path,
        end_time=args.end_time,
        max_lines=args.max_lines,
    )

    if result.last_time_scanned is not None:
        last_t_str = f"{result.last_time_scanned:,} s"
    else:
        last_t_str = "None"
    print("\nExecution Summary:")
    print(f"  - Rows Scanned:         {result.total_rows_scanned:,}")
    print(f"  - Last Time Scanned:    {last_t_str}")
    print(f"  - Elapsed Time:         {result.elapsed_seconds:.2f} seconds")
    print(f"  - Processing Throughput: {result.throughput_lines_per_sec:,.0f} lines/sec")
    print(f"  - Peak Memory (RSS):    {result.peak_memory_mib:.2f} MiB")

    print("\nFinal Seen-Set Sizes:")
    for key, size in result.seen_set_sizes.items():
        print(f"  - {key:<20}: {size:,}")

    print("\nPer-Day Candidate Pool Comparison:")
    hdr1 = (
        f"  {'Day':<6} | {'ALL Rows':<11} | {'ALL Pos':<8} | {'LOGON Rows':<11} | "
        f"{'LOGON Pos':<10} | {'Distinct Src':<12} | {'Distinct Dst':<12} | "
        f"{'Distinct (U,D)':<14}"
    )
    print(hdr1)
    print("  " + "-" * (len(hdr1) - 2))
    for d in result.days:
        all_m = result.pool_metrics["ALL"][d]
        logon_m = result.pool_metrics["LOGON"][d]
        print(
            f"  Day {d:<2d} | {all_m.rows:<11,} | {all_m.positive_rows:<8,} | "
            f"{logon_m.rows:<11,} | {logon_m.positive_rows:<10,} | "
            f"{logon_m.distinct_src_computers:<12,} | "
            f"{logon_m.distinct_dst_computers:<12,} | "
            f"{logon_m.distinct_user_host_pairs:<14,}"
        )

    print("\nEdge Novelty Profile in LOGON Pool:")
    hdr2 = (
        f"  {'Day':<6} | {'LOGON Rows':<11} | {'Novel Host':<11} | {'Novel User-H':<12} | "
        f"{'Positives':<10} | {'Novel Pos':<10} | {'Non-Novel Pos':<13}"
    )
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for d in result.days:
        m = result.pool_metrics["LOGON"][d]
        print(
            f"  Day {d:<2d} | {m.rows:<11,} | {m.novel_host_pair_rows:<11,} | "
            f"{m.novel_user_host_rows:<12,} | {m.positive_rows:<10,} | "
            f"{m.novel_positives_host_pair:<10,} | "
            f"{m.non_novel_positives_host_pair:<13,}"
        )

    print("\nUser Classes Breakdown (LOGON Pool):")
    total_logon = sum(result.user_classes_logon.values())
    total_pos = sum(result.user_classes_positive.values())
    hdr3 = (
        f"  {'Class':<12} | {'LOGON Rows':<12} | {'LOGON %':<9} | "
        f"{'Positives':<10} | {'Pos %':<7}"
    )
    print(hdr3)
    print("  " + "-" * (len(hdr3) - 2))
    for cls in ("ANONYMOUS", "MACHINE", "USER", "OTHER"):
        l_cnt = result.user_classes_logon.get(cls, 0)
        p_cnt = result.user_classes_positive.get(cls, 0)
        l_pct = (l_cnt / total_logon * 100.0) if total_logon > 0 else 0.0
        p_pct = (p_cnt / total_pos * 100.0) if total_pos > 0 else 0.0
        print(f"  {cls:<12} | {l_cnt:<12,} | {l_pct:<8.2f}% | {p_cnt:<10,} | {p_pct:<6.2f}%")

    print("\nRed Team Source Hosts Profile (LOGON Pool):")
    hdr4 = (
        f"  {'Host':<12} | {'Day':<6} | {'LOGON Rows':<11} | {'Distinct Dst':<12} | "
        f"{'Novel Host':<11} | {'Positives':<10}"
    )
    print(hdr4)
    print("  " + "-" * (len(hdr4) - 2))
    for host in result.red_team_source_hosts:
        for d in result.days:
            rh = result.red_team_source_metrics[host][d]
            if rh.rows > 0:
                print(
                    f"  {host:<12} | Day {d:<2d} | {rh.rows:<11,} | "
                    f"{rh.distinct_dst_computers:<12,} | "
                    f"{rh.novel_host_pair_rows:<11,} | {rh.positive_rows:<10,}"
                )

    # Save JSON artifact
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"\nSaved JSON analysis to: {args.json_out}")

    # Save Markdown doc if requested
    if args.doc_out is not None:
        args.doc_out.parent.mkdir(parents=True, exist_ok=True)
        md_text = generate_markdown_report(result)
        args.doc_out.write_text(md_text, encoding="utf-8")
        print(f"Saved Markdown report to: {args.doc_out}")


if __name__ == "__main__":
    main()
