"""Red Team ground truth label inspection and chaining analysis.

CRITICAL ARCHITECTURAL CONSTRAINT:
This module belongs strictly on the EVALUATION side of GraphSentinel.
It must NEVER be imported by features, graph, detection, models, or fusion modules.
Red Team labels represent ground truth annotations for offline evaluation and auditing.
They must not enter the feature engineering, graph construction, or model inference
pipelines under any circumstances.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RedTeamRow:
    """Immutable representation of a single Red Team compromise event."""

    time: int
    user: str
    src: str
    dst: str
    line_no: int


@dataclass
class RedTeamReadReport:
    """Report detailing ingestion outcomes and malformed line diagnostics."""

    path: str
    lines_read: int = 0
    valid_count: int = 0
    header_present: bool = False
    header: str | None = None
    malformed_count: int = 0
    malformed_rows: list[dict[str, Any]] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)


class DisjointSetUnion:
    """Union-Find (Disjoint Set Union) data structure with path compression and rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.size = [1] * n

    def find(self, i: int) -> int:
        root = i
        while root != self.parent[root]:
            root = self.parent[root]
        curr = i
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, i: int, j: int) -> None:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.size[root_i] += self.size[root_j]
            if self.rank[root_i] == self.rank[root_j]:
                self.rank[root_i] += 1

    def component_sizes(self) -> list[int]:
        sizes: list[int] = []
        for i in range(len(self.parent)):
            if self.parent[i] == i:
                sizes.append(self.size[i])
        return sizes


def read_redteam(path: str | Path) -> tuple[list[RedTeamRow], RedTeamReadReport]:
    """Stream a Red Team label file line-by-line and return valid rows and diagnostics.

    Expected format: time,user,src,dst (4 comma-delimited fields, integer time).
    If the first line has a non-integer time, it is reported as a header and skipped.
    Malformed lines are recorded with specific failure reasons and not silently dropped.

    Args:
        path: Filepath to the raw or gzipped redteam text file.

    Returns:
        tuple of (valid_rows, report)
    """
    path_obj = Path(path)
    report = RedTeamReadReport(path=str(path_obj))
    rows: list[RedTeamRow] = []

    # Support opening gzipped or plain text transparently
    opener = gzip.open if str(path_obj).endswith(".gz") else open

    with opener(path_obj, "rt", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            report.lines_read += 1
            line = raw_line.rstrip("\r\n")

            parts = line.split(",")

            if line_no == 1:
                first_part = parts[0].strip() if parts else ""
                try:
                    int(first_part)
                except ValueError:
                    report.header_present = True
                    report.header = line
                    continue

            if len(parts) != 4:
                reason = "wrong field count"
                report.malformed_count += 1
                report.malformed_rows.append({
                    "line_no": line_no,
                    "raw": raw_line,
                    "reason": reason,
                })
                report.reasons[reason] = report.reasons.get(reason, 0) + 1
                continue

            if any(len(p.strip()) == 0 for p in parts):
                reason = "empty field"
                report.malformed_count += 1
                report.malformed_rows.append({
                    "line_no": line_no,
                    "raw": raw_line,
                    "reason": reason,
                })
                report.reasons[reason] = report.reasons.get(reason, 0) + 1
                continue

            try:
                t = int(parts[0].strip())
            except ValueError:
                reason = "non-integer time"
                report.malformed_count += 1
                report.malformed_rows.append({
                    "line_no": line_no,
                    "raw": raw_line,
                    "reason": reason,
                })
                report.reasons[reason] = report.reasons.get(reason, 0) + 1
                continue

            user = parts[1].strip()
            src = parts[2].strip()
            dst = parts[3].strip()

            rows.append(RedTeamRow(time=t, user=user, src=src, dst=dst, line_no=line_no))
            report.valid_count += 1

    return rows, report


def dedupe_rows(rows: list[RedTeamRow]) -> tuple[list[RedTeamRow], int]:
    """Remove exact duplicate events (same time, user, src, dst), preserving the first occurrence.

    Args:
        rows: Sequence of parsed RedTeamRow objects.

    Returns:
        tuple of (unique_rows, duplicate_count)
    """
    seen: set[tuple[int, str, str, str]] = set()
    unique_rows: list[RedTeamRow] = []
    duplicate_count = 0
    for row in rows:
        key = (row.time, row.user, row.src, row.dst)
        if key in seen:
            duplicate_count += 1
        else:
            seen.add(key)
            unique_rows.append(row)
    return unique_rows, duplicate_count


def link_depths(rows: list[RedTeamRow], gap_seconds: int, same_user: bool) -> list[int]:
    """Compute descriptive chain depths under an assumed temporal-spatial linking rule.

    Event j LINKS FROM event i if and only if:
      - t_j > t_i (strictly later; equal timestamps never link)
      - dst_i == src_j (spatial continuation)
      - t_j - t_i <= gap_seconds (temporal proximity)
      - (user_i == user_j if same_user is True)

    depth[j] = 1 + max(depth[i] over all linking i), or 1 if none.

    Args:
        rows: Unique RedTeamRow events.
        gap_seconds: Maximum allowable time gap in seconds between linking events.
        same_user: Whether linking requires identical user identities.

    Returns:
        List of integer depths aligned with the rows sorted by (time, line_no).
    """
    sorted_rows = sorted(rows, key=lambda r: (r.time, r.line_no))
    n = len(sorted_rows)
    depths = [1] * n

    for j in range(n):
        max_linking_depth = 0
        for i in range(j - 1, -1, -1):
            dt = sorted_rows[j].time - sorted_rows[i].time
            if dt > gap_seconds:
                break
            if (
                dt > 0
                and sorted_rows[i].dst == sorted_rows[j].src
                and (not same_user or sorted_rows[i].user == sorted_rows[j].user)
            ):
                if depths[i] > max_linking_depth:
                    max_linking_depth = depths[i]
        if max_linking_depth > 0:
            depths[j] = 1 + max_linking_depth

    return depths


def components(rows: list[RedTeamRow], gap_seconds: int, same_user: bool) -> list[int]:
    """Compute weakly connected component sizes of the link relation using Union-Find.

    Args:
        rows: Unique RedTeamRow events.
        gap_seconds: Maximum allowable time gap in seconds between linking events.
        same_user: Whether linking requires identical user identities.

    Returns:
        List of component sizes sorted descending.
    """
    sorted_rows = sorted(rows, key=lambda r: (r.time, r.line_no))
    n = len(sorted_rows)
    if n == 0:
        return []

    dsu = DisjointSetUnion(n)
    for j in range(n):
        for i in range(j - 1, -1, -1):
            dt = sorted_rows[j].time - sorted_rows[i].time
            if dt > gap_seconds:
                break
            if (
                dt > 0
                and sorted_rows[i].dst == sorted_rows[j].src
                and (not same_user or sorted_rows[i].user == sorted_rows[j].user)
            ):
                dsu.union(i, j)

    return sorted(dsu.component_sizes(), reverse=True)
