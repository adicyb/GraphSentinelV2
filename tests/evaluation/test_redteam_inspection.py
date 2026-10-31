"""Tests for Red Team label inspection, chaining depths, and connected components."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.evaluation.redteam_inspection import (  # noqa: E402
    RedTeamRow,
    components,
    dedupe_rows,
    link_depths,
    read_redteam,
)


def test_t1_linear_chain_depths() -> None:
    """T1: Linear sequence A->B->C->D with sufficient gap and same_user yields depths [1, 2, 3]."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U1", src="B", dst="C", line_no=2),
        RedTeamRow(time=300, user="U1", src="C", dst="D", line_no=3),
    ]
    depths = link_depths(rows, gap_seconds=1000, same_user=True)
    assert depths == [1, 2, 3]


def test_t2_gap_exceeded() -> None:
    """T2: Same rows with gap smaller than delta time yields no chaining [1, 1, 1]."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U1", src="B", dst="C", line_no=2),
        RedTeamRow(time=300, user="U1", src="C", dst="D", line_no=3),
    ]
    depths = link_depths(rows, gap_seconds=50, same_user=True)
    assert depths == [1, 1, 1]


def test_t3_same_user_constraint() -> None:
    """T3: User change breaks chaining if same_user is True, but chains if False."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U2", src="B", dst="C", line_no=2),
        RedTeamRow(time=300, user="U1", src="C", dst="D", line_no=3),
    ]
    assert link_depths(rows, gap_seconds=1000, same_user=True) == [1, 1, 1]
    assert link_depths(rows, gap_seconds=1000, same_user=False) == [1, 2, 3]


def test_t4_equal_timestamps_never_link() -> None:
    """T4: Simultaneous events sharing host continuity never link (strictly later required)."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=100, user="U1", src="B", dst="C", line_no=2),
    ]
    assert link_depths(rows, gap_seconds=1000, same_user=True) == [1, 1]


def test_t5_deduplication() -> None:
    """T5: Three identical rows deduplicate to 1 unique row with duplicate_count = 2."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=2),
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=3),
    ]
    unique_rows, duplicate_count = dedupe_rows(rows)
    assert len(unique_rows) == 1
    assert duplicate_count == 2
    assert unique_rows[0].line_no == 1


def test_t6_star_topology() -> None:
    """T6: Star fanout A->B, A->C, A->D has no host continuation -> depths [1, 1, 1]."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=110, user="U1", src="A", dst="C", line_no=2),
        RedTeamRow(time=120, user="U1", src="A", dst="D", line_no=3),
    ]
    assert link_depths(rows, gap_seconds=1000, same_user=True) == [1, 1, 1]


def test_t7_branch_topology() -> None:
    """T7: Branching tree A->B then B->C and B->D yields depths [1, 2, 2]."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U1", src="B", dst="C", line_no=2),
        RedTeamRow(time=210, user="U1", src="B", dst="D", line_no=3),
    ]
    assert link_depths(rows, gap_seconds=1000, same_user=True) == [1, 2, 2]


def test_t8_components() -> None:
    """T8: Connected components: T7 branch gives one of size 3; T6 star gives three of size 1."""
    t7_rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U1", src="B", dst="C", line_no=2),
        RedTeamRow(time=210, user="U1", src="B", dst="D", line_no=3),
    ]
    t6_rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=110, user="U1", src="A", dst="C", line_no=2),
        RedTeamRow(time=120, user="U1", src="A", dst="D", line_no=3),
    ]
    assert components(t7_rows, gap_seconds=1000, same_user=True) == [3]
    assert components(t6_rows, gap_seconds=1000, same_user=True) == [1, 1, 1]


def test_t9_read_redteam_diagnostics(tmp_path: Path) -> None:
    """T9: Streaming parser detects valid row, malformed rows with distinct reasons, 0 drops."""
    gz_path = tmp_path / "temp_redteam.txt.gz"
    content = "100,U1,A,B\n200,U2,B\nabc,U3,C,D\n"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.write(content)

    rows, report = read_redteam(gz_path)
    assert len(rows) == 1
    assert rows[0] == RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1)
    assert report.lines_read == 3
    assert report.valid_count == 1
    assert report.malformed_count == 2
    assert report.valid_count + report.malformed_count == report.lines_read

    reasons = {m["reason"] for m in report.malformed_rows}
    assert len(reasons) == 2
    assert "wrong field count" in reasons
    assert "non-integer time" in reasons


def test_t10_gap_boundary() -> None:
    """T10: Gap boundary check: delta = 100 links with gap 100 (<=), but not with gap 99."""
    rows = [
        RedTeamRow(time=100, user="U1", src="A", dst="B", line_no=1),
        RedTeamRow(time=200, user="U1", src="B", dst="C", line_no=2),
    ]
    assert link_depths(rows, gap_seconds=100, same_user=True) == [1, 2]
    assert link_depths(rows, gap_seconds=99, same_user=True) == [1, 1]
