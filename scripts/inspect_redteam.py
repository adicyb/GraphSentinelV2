"""Script to inspect LANL Red Team compromise events and generate Red Team inspection report.

Produces a factual, quantitative report of the Red Team labels without making
architectural or feasibility verdicts or recommending split boundaries.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import Counter
from pathlib import Path

# Ensure project src directory is importable
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.evaluation.redteam_inspection import (  # noqa: E402
    components,
    dedupe_rows,
    link_depths,
    read_redteam,
)


def run_inspection(
    input_path: Path | str = Path("data/raw/lanl/redteam.txt.gz"),
    output_path: Path | str = Path("local/reports/Redteam_Inspection.md"),
) -> None:
    """Read redteam labels, compute factual summary metrics, and write markdown report."""
    input_file = Path(input_path)
    output_file = Path(output_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    file_size_bytes = input_file.stat().st_size
    raw_rows, report = read_redteam(input_file)
    unique_rows, duplicate_count = dedupe_rows(raw_rows)

    # 1. File Section Metrics
    lines_read = report.lines_read
    header_present = report.header_present
    valid_count = report.valid_count
    malformed_count = report.malformed_count
    malformed_reasons = report.reasons
    unique_count = len(unique_rows)

    # 2. Time Section Metrics
    all_times = [r.time for r in unique_rows]
    min_time_sec = min(all_times) if all_times else 0
    max_time_sec = max(all_times) if all_times else 0
    min_time_days = min_time_sec / 86400.0
    max_time_days = max_time_sec / 86400.0

    # Check if raw file is time-sorted
    is_time_sorted = all(
        raw_rows[i].time <= raw_rows[i + 1].time for i in range(len(raw_rows) - 1)
    )

    # Day index counts (floor(time / 86400))
    day_counts: dict[int, int] = Counter(math.floor(r.time / 86400) for r in unique_rows)
    sorted_days = sorted(day_counts.keys())

    # Consecutive gap summary among sorted unique rows
    sorted_unique_rows = sorted(unique_rows, key=lambda r: (r.time, r.line_no))
    consecutive_gaps = [
        sorted_unique_rows[i + 1].time - sorted_unique_rows[i].time
        for i in range(len(sorted_unique_rows) - 1)
    ]
    min_gap = min(consecutive_gaps) if consecutive_gaps else 0
    median_gap = statistics.median(consecutive_gaps) if consecutive_gaps else 0
    max_gap = max(consecutive_gaps) if consecutive_gaps else 0

    # Timestamp sharing
    time_freq = Counter(all_times)
    shared_timestamps_count = sum(1 for cnt in time_freq.values() if cnt > 1)
    events_sharing_timestamp = sum(cnt for cnt in time_freq.values() if cnt > 1)

    # 3. Entity Section Metrics
    distinct_users = len({r.user for r in unique_rows})
    distinct_srcs = len({r.src for r in unique_rows})
    distinct_dsts = len({r.dst for r in unique_rows})

    src_counts = Counter(r.src for r in unique_rows)
    top_10_srcs = src_counts.most_common(10)

    user_counts = Counter(r.user for r in unique_rows)
    top_10_users = user_counts.most_common(10)

    src_eq_dst_count = sum(1 for r in unique_rows if r.src == r.dst)
    distinct_triples = len({(r.user, r.src, r.dst) for r in unique_rows})

    # 4. Chaining Sensitivity Table
    gaps = [60, 300, 900, 3600, 14400, 86400]
    sensitivity_rows: list[dict[str, object]] = []

    def format_gap_human(sec: int) -> str:
        if sec < 60:
            return f"{sec}s"
        if sec < 3600:
            return f"{sec // 60}m"
        return f"{sec // 3600}h"

    for gap in gaps:
        for same_user in [True, False]:
            depths = link_depths(unique_rows, gap_seconds=gap, same_user=same_user)
            comp_sizes = components(unique_rows, gap_seconds=gap, same_user=same_user)

            events_depth_ge_2 = sum(1 for d in depths if d >= 2)
            max_depth = max(depths) if depths else 0
            comps_ge_2 = sum(1 for s in comp_sizes if s >= 2)
            largest_comp = max(comp_sizes) if comp_sizes else 0

            sensitivity_rows.append({
                "gap": gap,
                "gap_human": format_gap_human(gap),
                "same_user": same_user,
                "events_ge_2": events_depth_ge_2,
                "max_depth": max_depth,
                "comps_ge_2": comps_ge_2,
                "largest_comp": largest_comp,
            })

    # Build Markdown Document
    md_lines: list[str] = [
        "# LANL Red Team Ground Truth Inspection Report",
        "",
        "> **Notice**: This document reports factual, quantitative findings from the LANL Red Team",
        "> compromise label file (`redteam.txt.gz`). It contains no feasibility verdicts on the",
        "> hop-index objective and no split boundary recommendations.",
        "",
        "---",
        "",
        "## 1. File Summary",
        "",
        f"- **File Path**: `{input_file.as_posix()}`",
        f"- **File Size**: `{file_size_bytes:,}` bytes",
        f"- **Lines Read**: `{lines_read:,}`",
        f"- **Header Present**: `{'Yes' if header_present else 'No'}`",
        f"- **Valid Rows**: `{valid_count:,}`",
        f"- **Malformed Rows**: `{malformed_count:,}`",
    ]

    if malformed_reasons:
        md_lines.append("  - Malformed breakdown by reason:")
        for reason, count in sorted(malformed_reasons.items()):
            md_lines.append(f"    - `{reason}`: {count}")
    else:
        md_lines.append("  - Malformed breakdown: None (all lines conformed to schema)")

    total_span_s = max_time_sec - min_time_sec
    total_span_d = total_span_s / 86400.0
    max_gap_d = max_gap / 86400.0

    md_lines.extend([
        f"- **Exact Duplicate Rows**: `{duplicate_count:,}` (removed)",
        f"- **Unique Rows**: `{unique_count:,}`",
        "",
        "---",
        "",
        "## 2. Temporal Distribution",
        "",
        f"- **Minimum Timestamp**: `{min_time_sec:,}` seconds "
        f"(`{min_time_days:.4f}` dataset-relative days)",
        f"- **Maximum Timestamp**: `{max_time_sec:,}` seconds "
        f"(`{max_time_days:.4f}` dataset-relative days)",
        f"- **Total Time Span**: `{total_span_s:,}` seconds (`{total_span_d:.4f}` days)",
        f"- **Chronologically Sorted**: `{'Yes' if is_time_sorted else 'No'}`",
        "- **Consecutive Event Gap Summary** (among unique events):",
        f"  - Minimum Gap: `{min_gap:,}` seconds",
        f"  - Median Gap: `{median_gap:,.1f}` seconds",
        f"  - Maximum Gap: `{max_gap:,}` seconds (`{max_gap_d:.4f}` days)",
        "- **Timestamp Sharing**:",
        f"  - Unique timestamps appearing more than once: `{shared_timestamps_count:,}`",
        f"  - Total events sharing a timestamp with at least one other event: "
        f"`{events_sharing_timestamp:,}` (out of {unique_count} unique events)",
        "",
        "### Events per Day Index (floor(time / 86400))",
        "",
        "| Day Index | Time Range (seconds) | Event Count | Share (%) |",
        "| :--- | :--- | :--- | :--- |",
    ])

    for day in sorted_days:
        cnt = day_counts[day]
        pct = (cnt / unique_count) * 100.0
        start_s = day * 86400
        end_s = ((day + 1) * 86400) - 1
        md_lines.append(f"| Day {day} | [{start_s:,} - {end_s:,}] | {cnt:,} | {pct:.2f}% |")

    self_loop_pct = (src_eq_dst_count / unique_count) * 100 if unique_count else 0.0

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Entity Distributions",
        "",
        f"- **Distinct Users**: `{distinct_users:,}`",
        f"- **Distinct Source Computers**: `{distinct_srcs:,}`",
        f"- **Distinct Destination Computers**: `{distinct_dsts:,}`",
        f"- **Rows with Self-Loop (src == dst)**: `{src_eq_dst_count:,}` "
        f"(`{self_loop_pct:.2f}%` of unique events)",
        f"- **Distinct (User, Source, Destination) Triples**: `{distinct_triples:,}`",
        "",
        "### Top 10 Source Computers",
        "",
        "| Rank | Source Computer | Event Count | Share (%) |",
        "| :--- | :--- | :--- | :--- |",
    ])

    for idx, (src, cnt) in enumerate(top_10_srcs, start=1):
        pct = (cnt / unique_count) * 100.0
        md_lines.append(f"| {idx} | `{src}` | {cnt:,} | {pct:.2f}% |")

    md_lines.extend([
        "",
        "### Top 10 Users",
        "",
        "| Rank | User | Event Count | Share (%) |",
        "| :--- | :--- | :--- | :--- |",
    ])

    for idx, (usr, cnt) in enumerate(top_10_users, start=1):
        pct = (cnt / unique_count) * 100.0
        md_lines.append(f"| {idx} | `{usr}` | {cnt:,} | {pct:.2f}% |")

    table_header = (
        "| Gap (seconds) | Gap (human) | Same User | Events Depth >= 2 | Max Depth | "
        "Components (size >= 2) | Largest Component |"
    )
    table_sep = (
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    )

    md_lines.extend([
        "",
        "---",
        "",
        "## 4. Chaining Sensitivity Table",
        "",
        "The following sensitivity analysis evaluates how varying the maximum linking time gap",
        "and user identity constraint affects the resulting chain depths and weakly connected",
        "component sizes over the set of unique Red Team events.",
        "",
        table_header,
        table_sep,
    ])

    for row in sensitivity_rows:
        md_lines.append(
            f"| {row['gap']} | {row['gap_human']} | `{'True' if row['same_user'] else 'False'}` | "
            f"{row['events_ge_2']} | {row['max_depth']} | {row['comps_ge_2']} | "
            f"{row['largest_comp']} |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 5. Formal Link Rule Definition",
        "",
        "Given the set of unique Red Team compromise events sorted chronologically by",
        "`(timestamp, original_line_number)`:",
        "",
        "An event $j$ **links from** an earlier event $i$ if and only if all four conditions hold:",
        "1. **Strict Temporal Precedence**: $t_j > t_i$. The linking event must occur strictly "
        "later.",
        "   Simultaneous events ($t_j == t_i$) never link under any circumstances.",
        "2. **Spatial Continuity (Host Continuation)**: $dst_i == src_j$. The destination computer "
        "of the earlier",
        "   event must match the source computer of the subsequent event.",
        "3. **Temporal Proximity**: $t_j - t_i \\le \\text{gap\\_seconds}$. The time difference "
        "between the two",
        "   events must not exceed the specified maximum window threshold.",
        "4. **Identity Constraint** (when `same_user` is `True`): $user_i == user_j$. Both events "
        "must share",
        "   the same authenticating user identity. When `same_user` is `False`, user identities "
        "are disregarded.",
        "",
        "The chain depth for event $j$ is recursively defined as:",
        "$$\\text{depth}[j] = 1 + \\max(\\{\\text{depth}[i] \\mid i \\text{ links to } j\\}), "
        "\\quad \\text{or } 1 \\text{ if no such } i \\text{ exists.}$$",
        "",
        "Weakly connected components are computed using Disjoint Set Union (Union-Find) over the "
        "undirected",
        "projection of all pairwise link relations.",
        "",
        "---",
        "",
        "## 6. Structural Limitations of Red Team Ground Truth",
        "",
        "- **Sparse Partial Annotations**: The 749 recorded events represent only a subset of "
        "activities that",
        "  human operators logged during red team exercises. They do not constitute an exhaustive "
        "or complete",
        "  audit of all malicious actions or host touches across the 58 days.",
        "- **No Ground-Truth Attack Path Graph**: The LANL dataset provides discrete point-in-time "
        "tuples",
        "  `(time, user, src, dst)` without explicit causality pointers, campaign IDs, or session "
        "identifiers.",
        "- **Chaining Depths Are Assumed-Rule Descriptive Statistics**: Any derived chain depths "
        "or component sizes",
        "  are mathematical statistics produced by applying the defined heuristic linking rule, "
        "not verified causal attack paths.",
        "",
    ])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Inspection complete. Written {len(md_lines)} lines to {output_file}")


if __name__ == "__main__":
    run_inspection()
