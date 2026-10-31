"""Candidate pools and edge novelty analysis for LANL authentication telemetry.

CRITICAL ARCHITECTURAL CONSTRAINT:
This module belongs strictly on the EVALUATION side of GraphSentinel.
It must NEVER be imported by features, graph, detection, models, or fusion modules.
Red Team labels represent ground truth annotations for offline evaluation and auditing.
They must not enter the feature engineering, graph construction, or model inference
pipelines under any circumstances.
"""

from __future__ import annotations

import gzip
import resource
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphsentinel.evaluation.redteam_inspection import (
    RedTeamRow,
    dedupe_rows,
    read_redteam,
)
from graphsentinel.ingestion.base import ParseFailure
from graphsentinel.ingestion.lanl.auth import parse_line as parse_auth_line


def classify_user(src_user: str) -> str:
    """Classify user account type based on the portion before '@'.

    Classes:
        - ANONYMOUS: exactly 'ANONYMOUS LOGON'
        - MACHINE: ends with '$'
        - USER: starts with 'U' followed only by digits
        - OTHER: any other format
    """
    user_part = src_user.split("@", 1)[0]
    if user_part == "ANONYMOUS LOGON":
        return "ANONYMOUS"
    if user_part.endswith("$"):
        return "MACHINE"
    if user_part.startswith("U") and user_part[1:].isdigit():
        return "USER"
    return "OTHER"


@dataclass
class DayPoolMetrics:
    """Per-day candidate pool metrics and novelty statistics."""

    rows: int = 0
    positive_rows: int = 0
    distinct_src_computers: int = 0
    distinct_dst_computers: int = 0
    distinct_user_host_pairs: int = 0
    novel_host_pair_rows: int = 0
    novel_positives_host_pair: int = 0
    non_novel_positives_host_pair: int = 0
    novel_user_host_rows: int = 0
    novel_positives_user_host: int = 0
    non_novel_positives_user_host: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "rows": self.rows,
            "positive_rows": self.positive_rows,
            "distinct_src_computers": self.distinct_src_computers,
            "distinct_dst_computers": self.distinct_dst_computers,
            "distinct_user_host_pairs": self.distinct_user_host_pairs,
            "novel_host_pair_rows": self.novel_host_pair_rows,
            "novel_positives_host_pair": self.novel_positives_host_pair,
            "non_novel_positives_host_pair": self.non_novel_positives_host_pair,
            "novel_user_host_rows": self.novel_user_host_rows,
            "novel_positives_user_host": self.novel_positives_user_host,
            "non_novel_positives_user_host": self.non_novel_positives_user_host,
        }


@dataclass
class RedHostDayMetrics:
    """Per-day statistics for a specific Red Team source host in the LOGON pool."""

    rows: int = 0
    distinct_dst_computers: int = 0
    novel_host_pair_rows: int = 0
    positive_rows: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "rows": self.rows,
            "distinct_dst_computers": self.distinct_dst_computers,
            "novel_host_pair_rows": self.novel_host_pair_rows,
            "positive_rows": self.positive_rows,
        }


@dataclass
class CandidateAnalysisResult:
    """Factual results of candidate pool profiling and edge novelty tracking."""

    total_rows_scanned: int
    last_time_scanned: int | None
    end_time: int
    elapsed_seconds: float
    throughput_lines_per_sec: float
    peak_memory_mib: float
    seen_set_sizes: dict[str, int]
    days: list[int]
    pool_metrics: dict[str, dict[int, DayPoolMetrics]]
    user_classes_logon: dict[str, int]
    user_classes_positive: dict[str, int]
    red_team_source_hosts: list[str]
    red_team_source_metrics: dict[str, dict[int, RedHostDayMetrics]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows_scanned": self.total_rows_scanned,
            "last_time_scanned": self.last_time_scanned,
            "end_time": self.end_time,
            "elapsed_seconds": self.elapsed_seconds,
            "throughput_lines_per_sec": self.throughput_lines_per_sec,
            "peak_memory_mib": self.peak_memory_mib,
            "seen_set_sizes": self.seen_set_sizes,
            "days": self.days,
            "pool_metrics": {
                pool: {str(day): metrics.to_dict() for day, metrics in day_dict.items()}
                for pool, day_dict in self.pool_metrics.items()
            },
            "user_classes_logon": self.user_classes_logon,
            "user_classes_positive": self.user_classes_positive,
            "red_team_source_hosts": self.red_team_source_hosts,
            "red_team_source_metrics": {
                host: {str(day): m.to_dict() for day, m in day_dict.items()}
                for host, day_dict in self.red_team_source_metrics.items()
            },
        }


def run_candidate_analysis(
    auth_path: str | Path,
    redteam_path: str | Path,
    end_time: int = 1296000,
    max_lines: int | None = None,
) -> CandidateAnalysisResult:
    """Stream authentication telemetry and compute per-day candidate pool and novelty statistics.

    Args:
        auth_path: Path to auth.txt.gz or plain text auth file.
        redteam_path: Path to redteam.txt.gz or plain text ground truth file.
        end_time: Exclusive upper bound on dataset-relative seconds (default 1,296,000).
        max_lines: Optional limit on the number of scanned authentication lines.

    Returns:
        CandidateAnalysisResult containing exhaustive per-day metrics.
    """
    start_wall_time = time.perf_counter()

    # 1. Ingest and deduplicate Red Team keys
    raw_red_rows, _ = read_redteam(redteam_path)
    unique_red_rows, _ = dedupe_rows(raw_red_rows)

    red_by_pair: dict[tuple[str, str], list[RedTeamRow]] = {}
    for r in unique_red_rows:
        pair = (r.src, r.dst)
        if pair not in red_by_pair:
            red_by_pair[pair] = []
        red_by_pair[pair].append(r)

    red_team_source_hosts = sorted(set(r.src for r in unique_red_rows))

    # 2. String interning dictionaries for memory compactness
    user_to_id: dict[str, int] = {}
    comp_to_id: dict[str, int] = {}

    def get_comp_id(name: str) -> int:
        val = comp_to_id.get(name)
        if val is None:
            val = len(comp_to_id)
            comp_to_id[name] = val
        return val

    def get_user_id(name: str) -> int:
        val = user_to_id.get(name)
        if val is None:
            val = len(user_to_id)
            user_to_id[name] = val
        return val

    # 3. Seen-sets for novelty tracking (4 independent sets)
    seen_host_pair: dict[str, set[int]] = {"ALL": set(), "LOGON": set()}
    seen_user_host: dict[str, set[int]] = {"ALL": set(), "LOGON": set()}

    # 4. Per-day tracking structures
    pools = ("ALL", "LOGON")
    pool_metrics: dict[str, dict[int, DayPoolMetrics]] = {
        "ALL": defaultdict(DayPoolMetrics),
        "LOGON": defaultdict(DayPoolMetrics),
    }

    day_pool_src_comps: dict[str, dict[int, set[int]]] = {
        "ALL": defaultdict(set),
        "LOGON": defaultdict(set),
    }
    day_pool_dst_comps: dict[str, dict[int, set[int]]] = {
        "ALL": defaultdict(set),
        "LOGON": defaultdict(set),
    }
    day_pool_user_dst: dict[str, dict[int, set[int]]] = {
        "ALL": defaultdict(set),
        "LOGON": defaultdict(set),
    }

    # Red Team source host tracking: host -> day -> metrics
    red_host_metrics: dict[str, dict[int, RedHostDayMetrics]] = {
        host: defaultdict(RedHostDayMetrics) for host in red_team_source_hosts
    }
    day_red_dst: dict[str, dict[int, set[int]]] = {
        host: defaultdict(set) for host in red_team_source_hosts
    }

    # User class counters over the full window
    user_classes_logon: dict[str, int] = {
        "ANONYMOUS": 0,
        "MACHINE": 0,
        "USER": 0,
        "OTHER": 0,
    }
    user_classes_positive: dict[str, int] = {
        "ANONYMOUS": 0,
        "MACHINE": 0,
        "USER": 0,
        "OTHER": 0,
    }

    observed_days: set[int] = set()

    auth_path_obj = Path(auth_path)
    opener = gzip.open if str(auth_path_obj).endswith(".gz") else open

    rows_scanned = 0
    last_time_scanned: int | None = None
    prev_auth_time: int | None = None

    with opener(auth_path_obj, "rb") as f:
        for line_no, raw_bytes in enumerate(f, start=1):
            if max_lines is not None and rows_scanned >= max_lines:
                break

            try:
                raw_str = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue

            line = raw_str.rstrip("\r\n")
            if not line:
                continue

            res = parse_auth_line(line)
            if isinstance(res, ParseFailure):
                continue

            auth = res

            # Sort guard: verify non-decreasing timestamp ordering
            if prev_auth_time is not None and auth.time < prev_auth_time:
                raise ValueError(
                    f"Out-of-order auth record encountered: {auth.time} < {prev_auth_time} "
                    f"at line {line_no}"
                )
            prev_auth_time = auth.time

            # End boundary guard: exclusive upper bound
            if auth.time >= end_time:
                break

            rows_scanned += 1
            last_time_scanned = auth.time
            day = auth.time // 86400
            observed_days.add(day)

            # Ground truth positive check (Rule L1)
            candidates = red_by_pair.get((auth.src_computer, auth.dst_computer))
            is_positive = False
            if candidates is not None:
                for red in candidates:
                    if red.time == auth.time and red.user == auth.src_user:
                        is_positive = True
                        break

            # Encode entities to compact integer keys
            s_id = get_comp_id(auth.src_computer)
            d_id = get_comp_id(auth.dst_computer)
            u_id = get_user_id(auth.src_user)

            host_pair_key = (s_id << 32) | d_id
            user_host_key = (u_id << 32) | d_id

            is_logon = auth.orientation == "LogOn"

            # User classification for LOGON pool
            if is_logon:
                u_class = classify_user(auth.src_user)
                user_classes_logon[u_class] += 1
                if is_positive:
                    user_classes_positive[u_class] += 1

            # Pre-check novelty in LOGON pool before adding to seen set
            is_novel_host_pair_logon = is_logon and (host_pair_key not in seen_host_pair["LOGON"])

            # Update candidate pools
            applicable_pools = ("ALL", "LOGON") if is_logon else ("ALL",)

            for p in applicable_pools:
                m = pool_metrics[p][day]
                m.rows += 1
                if is_positive:
                    m.positive_rows += 1

                day_pool_src_comps[p][day].add(s_id)
                day_pool_dst_comps[p][day].add(d_id)
                day_pool_user_dst[p][day].add(user_host_key)

                # Novelty under HOST_PAIR
                if host_pair_key not in seen_host_pair[p]:
                    seen_host_pair[p].add(host_pair_key)
                    m.novel_host_pair_rows += 1
                    if is_positive:
                        m.novel_positives_host_pair += 1
                else:
                    if is_positive:
                        m.non_novel_positives_host_pair += 1

                # Novelty under USER_HOST
                if user_host_key not in seen_user_host[p]:
                    seen_user_host[p].add(user_host_key)
                    m.novel_user_host_rows += 1
                    if is_positive:
                        m.novel_positives_user_host += 1
                else:
                    if is_positive:
                        m.non_novel_positives_user_host += 1

            # Red Team source host metrics in LOGON pool
            if is_logon and auth.src_computer in red_host_metrics:
                h_metrics = red_host_metrics[auth.src_computer][day]
                h_metrics.rows += 1
                day_red_dst[auth.src_computer][day].add(d_id)
                if is_novel_host_pair_logon:
                    h_metrics.novel_host_pair_rows += 1
                if is_positive:
                    h_metrics.positive_rows += 1

    elapsed = time.perf_counter() - start_wall_time
    throughput = (rows_scanned / elapsed) if elapsed > 0 else 0.0

    # Max RSS in MiB (ru_maxrss is in KiB on Linux)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_memory_mib = usage.ru_maxrss / 1024.0

    # Consolidate days list
    days_list = sorted(observed_days) if observed_days else [0]

    # Finalize distinct entity counts per day per pool
    final_pool_metrics: dict[str, dict[int, DayPoolMetrics]] = {"ALL": {}, "LOGON": {}}
    for p in pools:
        for d in days_list:
            m = pool_metrics[p][d]
            m.distinct_src_computers = len(day_pool_src_comps[p][d])
            m.distinct_dst_computers = len(day_pool_dst_comps[p][d])
            m.distinct_user_host_pairs = len(day_pool_user_dst[p][d])
            final_pool_metrics[p][d] = m

    # Finalize distinct destination counts for red hosts
    final_red_host_metrics: dict[str, dict[int, RedHostDayMetrics]] = {}
    for host in red_team_source_hosts:
        final_red_host_metrics[host] = {}
        for d in days_list:
            rh = red_host_metrics[host][d]
            rh.distinct_dst_computers = len(day_red_dst[host][d])
            final_red_host_metrics[host][d] = rh

    seen_set_sizes = {
        "all_host_pair": len(seen_host_pair["ALL"]),
        "all_user_host": len(seen_user_host["ALL"]),
        "logon_host_pair": len(seen_host_pair["LOGON"]),
        "logon_user_host": len(seen_user_host["LOGON"]),
    }

    return CandidateAnalysisResult(
        total_rows_scanned=rows_scanned,
        last_time_scanned=last_time_scanned,
        end_time=end_time,
        elapsed_seconds=elapsed,
        throughput_lines_per_sec=throughput,
        peak_memory_mib=peak_memory_mib,
        seen_set_sizes=seen_set_sizes,
        days=days_list,
        pool_metrics=final_pool_metrics,
        user_classes_logon=user_classes_logon,
        user_classes_positive=user_classes_positive,
        red_team_source_hosts=red_team_source_hosts,
        red_team_source_metrics=final_red_host_metrics,
    )


def generate_markdown_report(result: CandidateAnalysisResult) -> str:
    """Generate a clean, factual Markdown report summarizing candidate pool findings."""
    last_t_str = (
        f"`{result.last_time_scanned:,}`s ({result.last_time_scanned / 86400:.4f} days)"
        if result.last_time_scanned is not None
        else "`None`"
    )

    md: list[str] = [
        "# Authentication Candidate Pools and Edge Novelty Analysis",
        "",
        "> **Notice**: This document reports factual, quantitative findings from analyzing",
        "> authentication candidate pools and edge novelty within the multimodal window",
        "> (Days 0 to 14, times t < 1,296,000s). It contains no split recommendations and",
        "> no model code.",
        "",
        "---",
        "",
        "## 1. Execution Summary and Window Bounds",
        "",
        f"- **Authentication Rows Scanned**: `{result.total_rows_scanned:,}`",
        f"- **Last Timestamp Scanned**: {last_t_str}",
        f"- **End Time (Exclusive Upper Bound)**: `{result.end_time:,}`s "
        f"({result.end_time / 86400:.1f} days)",
        f"- **Execution Elapsed Time**: `{result.elapsed_seconds:.2f}` seconds",
        f"- **Streaming Throughput**: `{result.throughput_lines_per_sec:,.0f}` lines/sec",
        f"- **Peak Memory Usage (ru_maxrss)**: `{result.peak_memory_mib:.2f}` MiB",
        "",
        "### Final Seen-Set Sizes",
        "",
        f"- **ALL Pool - Host Pairs `(src, dst)`**: `{result.seen_set_sizes['all_host_pair']:,}`",
        f"- **ALL Pool - User-Host Pairs `(user, dst)`**: "
        f"`{result.seen_set_sizes['all_user_host']:,}`",
        f"- **LOGON Pool - Host Pairs `(src, dst)`**: "
        f"`{result.seen_set_sizes['logon_host_pair']:,}`",
        f"- **LOGON Pool - User-Host Pairs `(user, dst)`**: "
        f"`{result.seen_set_sizes['logon_user_host']:,}`",
        "",
        "---",
        "",
        "## 2. Per-Day Candidate Pool Comparison",
        "",
        "| Day | ALL Rows | ALL Positives | LOGON Rows | LOGON Positives | "
        "Distinct Src | Distinct Dst | Distinct (User, Dst) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for d in result.days:
        all_m = result.pool_metrics["ALL"][d]
        logon_m = result.pool_metrics["LOGON"][d]
        md.append(
            f"| Day {d:2d} | {all_m.rows:,} | {all_m.positive_rows:,} | "
            f"{logon_m.rows:,} | {logon_m.positive_rows:,} | "
            f"{logon_m.distinct_src_computers:,} | {logon_m.distinct_dst_computers:,} | "
            f"{logon_m.distinct_user_host_pairs:,} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 3. Edge Novelty Profile in LOGON Candidate Pool",
        "",
        "| Day | LOGON Rows | Novel Host-Pairs | Novel User-Hosts | "
        "Positives | Novel Pos (Host-Pair) | Non-Novel Pos (Host-Pair) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for d in result.days:
        m = result.pool_metrics["LOGON"][d]
        md.append(
            f"| Day {d:2d} | {m.rows:,} | {m.novel_host_pair_rows:,} | "
            f"{m.novel_user_host_rows:,} | {m.positive_rows:,} | "
            f"{m.novel_positives_host_pair:,} | {m.non_novel_positives_host_pair:,} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 4. User Class Breakdown (LOGON Pool)",
        "",
        "| User Class | LOGON Total Rows | LOGON Share (%) | Positive Rows | Positive Share (%) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])

    total_logon = sum(result.user_classes_logon.values())
    total_pos = sum(result.user_classes_positive.values())
    for cls in ("ANONYMOUS", "MACHINE", "USER", "OTHER"):
        l_cnt = result.user_classes_logon.get(cls, 0)
        p_cnt = result.user_classes_positive.get(cls, 0)
        l_pct = (l_cnt / total_logon * 100.0) if total_logon > 0 else 0.0
        p_pct = (p_cnt / total_pos * 100.0) if total_pos > 0 else 0.0
        md.append(f"| `{cls}` | {l_cnt:,} | {l_pct:.2f}% | {p_cnt:,} | {p_pct:.2f}% |")

    md.extend([
        "",
        "---",
        "",
        "## 5. Red Team Source Hosts Profile (LOGON Pool)",
        "",
        "| Source Host | Day | LOGON Rows | Distinct Dst | Novel Host-Pairs | Positive Rows |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for host in result.red_team_source_hosts:
        for d in result.days:
            rh = result.red_team_source_metrics[host][d]
            if rh.rows > 0:
                md.append(
                    f"| `{host}` | Day {d:2d} | {rh.rows:,} | "
                    f"{rh.distinct_dst_computers:,} | {rh.novel_host_pair_rows:,} | "
                    f"{rh.positive_rows:,} |"
                )

    md.extend([
        "",
        "---",
        "",
        "No split or model recommendation is made in this document.",
        "",
    ])

    return "\n".join(md)

