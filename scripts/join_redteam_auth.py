"""CLI script to execute the Red Team to Authentication telemetry join and generate reports.

Produces factual matching metrics across user variants and temporal tolerances without
recommending label definitions or rendering verdicts on the evaluation unit.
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

from graphsentinel.evaluation.redteam_auth_join import (  # noqa: E402
    RedteamAuthJoinResult,
    run_join,
)


def format_markdown_report(result: RedteamAuthJoinResult) -> str:
    """Format matching results into a structured factual Markdown report."""
    md: list[str] = [
        "# Red Team Ground Truth to Authentication Telemetry Join Report",
        "",
        "> **Notice**: This document reports factual, quantitative findings from matching the",
        "> 715 unique Red Team compromise keys against LANL authentication telemetry. It contains",
        "> no recommended label definitions and no verdicts on the evaluation unit.",
        "",
        "---",
        "",
        "## 1. Execution Summary and Early-Stop Bounds",
        "",
        f"- **Total Unique Red Team Keys**: `{result.total_unique_red_keys:,}`",
        f"- **Authentication Rows Scanned**: `{result.rows_scanned:,}`",
    ]

    if result.last_time_scanned is not None:
        last_d = result.last_time_scanned / 86400.0
        md.append(
            f"- **Last Timestamp Scanned**: `{result.last_time_scanned:,}`s "
            f"(`{last_d:.4f}` dataset-relative days)"
        )
    else:
        md.append("- **Last Timestamp Scanned**: `None`")

    max_t_d = result.max_red_time / 86400.0
    thresh_d = result.early_stop_threshold / 86400.0

    md.extend([
        f"- **Max Red Team Timestamp**: `{result.max_red_time:,}`s (`{max_t_d:.4f}` days)",
        f"- **Max Tolerance In Use**: `{result.max_tolerance:,}` seconds",
        f"- **Early-Stop Threshold**: `{result.early_stop_threshold:,}`s (`{thresh_d:.4f}` days)",
        f"- **Elapsed Execution Time**: `{result.elapsed_seconds:.2f}` seconds",
        f"- **Processing Throughput**: `{result.throughput_lines_per_sec:,.0f}` lines/second",
        "",
        "---",
        "",
        "## 2. Match Matrix by Variant and Tolerance",
        "",
        "The following matrix details matches under three user alignment hypotheses:",
        "- `U_SRC`: `red.user == auth.src_user`",
        "- `U_DST`: `red.user == auth.dst_user`",
        "- `U_NONE`: user identity ignored (`red.src == auth.src` and `red.dst == auth.dst` only)",
        "",
        "| Variant | Tolerance (s) | Matched Red Keys | Red Match Rate (%) | Matched Auth Rows |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])

    for v in result.variants:
        for tol in result.tolerances:
            data = result.match_matrix[v][tol]
            m_keys = data["matched_keys"]
            m_auth = data["matched_auth_rows"]
            tot = result.total_unique_red_keys
            rate = (m_keys / tot * 100.0) if tot > 0 else 0.0
            md.append(f"| `{v}` | {tol} | {m_keys:,} / {tot:,} | {rate:.2f}% | {m_auth:,} |")

    md.extend([
        "",
        "---",
        "",
        f"## 3. Detailed Profile for Main Variant (`{result.main_variant}` at Tolerance 0)",
        "",
        "- **Selection Criteria**: Highest exact-time matched-key count "
        "(tie-break: alphabetical by variant name).",
        f"- **Selected Main Variant**: `{result.main_variant}`",
        "",
        "### Matches per Red Team Key Distribution",
        "",
        "| Match Bucket | Key Count | Share of Total Keys (%) |",
        "| :--- | :--- | :--- |",
    ])

    tot = result.total_unique_red_keys
    for bucket, count in result.main_matches_per_key_distribution.items():
        pct = (count / tot * 100.0) if tot > 0 else 0.0
        md.append(f"| `{bucket}` | {count:,} | {pct:.2f}% |")

    md.extend([
        "",
        "### Categorical Distributions Among Matched Authentication Rows",
        "",
        "- **Authentication Orientation**:",
    ])
    for val, cnt in sorted(
        result.main_matched_orientations.items(), key=lambda kv: kv[1], reverse=True
    ):
        md.append(f"  - `{val}`: {cnt:,}")

    md.append("- **Logon Type**:")
    for val, cnt in sorted(
        result.main_matched_logon_types.items(), key=lambda kv: kv[1], reverse=True
    ):
        md.append(f"  - `{val}`: {cnt:,}")

    md.append("- **Authentication Type**:")
    for val, cnt in sorted(
        result.main_matched_auth_types.items(), key=lambda kv: kv[1], reverse=True
    ):
        md.append(f"  - `{val}`: {cnt:,}")

    md.append("- **Authentication Result**:")
    for val, cnt in sorted(
        result.main_matched_results.items(), key=lambda kv: kv[1], reverse=True
    ):
        md.append(f"  - `{val}`: {cnt:,}")

    md.extend([
        "",
        "### Sample Keys with Zero Matches (up to 30)",
        "",
    ])

    if result.main_zero_match_keys:
        md.extend([
            "| Time (s) | User | Source Computer | Destination Computer | Line No |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for k in result.main_zero_match_keys[:30]:
            t_val, u_val = k["time"], k["user"]
            s_val, d_val, l_no = k["src"], k["dst"], k["line_no"]
            md.append(f"| {t_val:,} | `{u_val}` | `{s_val}` | `{d_val}` | {l_no:,} |")
    else:
        md.append("All unique Red Team keys matched >= 1 authentication row at tol 0.")

    md.extend([
        "",
        "---",
        "",
        "## 4. Label Ambiguity Quantification",
        "",
        f"- **Ambiguity Count (Tolerance 0)**: `{result.ambiguity_count:,}` authentication rows",
        "- **Definition**: Number of authentication rows occurring at the same timestamp between",
        "  the same `(src_computer, dst_computer)` pair as a Red Team key but with differing",
        f"  user identity (`U_NONE` matched rows minus `{result.main_variant}` matched rows).",
        "",
        "---",
        "",
        "## 5. Architectural Invariants and Safeguards",
        "",
        "- **Monotonic Timestamp Guard**: Auth rows must satisfy `t >= t_prev`.",
        "- **Early Stop Invariant**: Telemetry stream halts at `t > max_red_time + max_tol`.",
        "- **Decoupled Evaluation**: This module is strictly an offline verification utility.",
        "",
    ])

    return "\n".join(md)


def main() -> None:
    """Parse CLI options and execute Red Team to Authentication join."""
    parser = argparse.ArgumentParser(
        description="Factual join between Red Team compromise keys and LANL authentication logs."
    )
    parser.add_argument(
        "--auth-path",
        type=Path,
        default=Path("data/raw/lanl/auth.txt.gz"),
        help="Path to authentication telemetry file (default: data/raw/lanl/auth.txt.gz)",
    )
    parser.add_argument(
        "--redteam-path",
        type=Path,
        default=Path("data/raw/lanl/redteam.txt.gz"),
        help="Path to Red Team label file (default: data/raw/lanl/redteam.txt.gz)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Optional upper bound on auth lines scanned (default: none / early-stop only)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/join/redteam_auth_join.json"),
        help="Path to output JSON summary (default: artifacts/join/redteam_auth_join.json)",
    )
    parser.add_argument(
        "--doc-out",
        type=Path,
        default=Path("local/reports/Redteam_Auth_Join.md"),
        help=(
            "Path to output formatted Markdown report "
            "(default: local/reports/Redteam_Auth_Join.md)"
        ),
    )

    args = parser.parse_args()

    print("=" * 70)
    print("GraphSentinel: Red Team Ground Truth to Auth Telemetry Join")
    print(f"Auth Source:    {args.auth_path}")
    print(f"Red Team File:  {args.redteam_path}")
    if args.max_lines is not None:
        print(f"Max Lines:      {args.max_lines:,}")
    print("=" * 70)

    result = run_join(
        auth_path=args.auth_path,
        redteam_path=args.redteam_path,
        tolerances=(0, 1, 2, 5, 10, 60),
        max_lines=args.max_lines,
    )

    print("\nExecution Complete:")
    print(f"  - Rows Scanned:           {result.rows_scanned:,}")
    print(f"  - Last Time Scanned:      {result.last_time_scanned}s")
    print(f"  - Elapsed Time:           {result.elapsed_seconds:.2f} seconds")
    print(f"  - Throughput:             {result.throughput_lines_per_sec:,.0f} lines/sec")
    print(f"  - Early Stop Threshold:   {result.early_stop_threshold:,}s")
    print(f"  - Total Red Team Keys:    {result.total_unique_red_keys:,}")

    print("\nMatch Matrix (Variant x Tolerance):")
    hdr = f"  {'Variant':<8} | {'Tol':<3} | {'Keys':<10} | {'Rate':<8} | {'Auth Rows':<11}"
    print(hdr)
    print(f"  {'-'*8}-+-{'-'*3}-+-{'-'*10}-+-{'-'*8}-+-{'-'*11}")
    tot = result.total_unique_red_keys
    for v in result.variants:
        for tol in result.tolerances:
            data = result.match_matrix[v][tol]
            mk = data["matched_keys"]
            ma = data["matched_auth_rows"]
            rate = (mk / tot * 100.0) if tot > 0 else 0.0
            print(f"  {v:<8} | {tol:<3} | {mk:<10,} | {rate:<7.2f}% | {ma:<11,}")

    print(f"\nMain Variant: {result.main_variant} (at tolerance 0)")
    print(f"  - Matches per Key Distribution: {result.main_matches_per_key_distribution}")
    print(f"  - Label Ambiguity Count:        {result.ambiguity_count:,} auth rows")
    print(f"  - Zero Match Keys:              {len(result.main_zero_match_keys):,}")

    # Write JSON output
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"\nSaved JSON report to: {args.json_out}")

    # Write Markdown doc output if requested
    if args.doc_out is not None:
        args.doc_out.parent.mkdir(parents=True, exist_ok=True)
        md_content = format_markdown_report(result)
        args.doc_out.write_text(md_content, encoding="utf-8")
        print(f"Saved Markdown report to: {args.doc_out}")


if __name__ == "__main__":
    main()
