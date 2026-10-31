"""Unit tests for LANL process execution telemetry parsing (P1-P3)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ParseFailure  # noqa: E402
from graphsentinel.ingestion.lanl.proc import parse_line  # noqa: E402
from graphsentinel.ingestion.lanl.records import ProcRecord  # noqa: E402


def test_p1_valid_proc_parsing() -> None:
    """P1: Parses Start and End correctly; different event_type records are not equal."""
    line_start = "1,C1$@DOM1,C1,P16,Start"
    line_end = "1,C1$@DOM1,C1,P16,End"
    rec_start = parse_line(line_start)
    rec_end = parse_line(line_end)
    assert isinstance(rec_start, ProcRecord)
    assert isinstance(rec_end, ProcRecord)
    assert rec_start.event_type == "Start"
    assert rec_end.event_type == "End"
    assert rec_start != rec_end


def test_p2_invalid_event_type() -> None:
    """P2: event_type 'start' or 'Stop' fails with INVALID_EVENT_TYPE."""
    res_lower = parse_line("1,C1$@DOM1,C1,P16,start")
    assert isinstance(res_lower, ParseFailure)
    assert res_lower.reason == "INVALID_EVENT_TYPE"

    res_stop = parse_line("1,C1$@DOM1,C1,P16,Stop")
    assert isinstance(res_stop, ParseFailure)
    assert res_stop.reason == "INVALID_EVENT_TYPE"


def test_p3_wrong_field_count() -> None:
    """P3: A 4-field line returns WRONG_FIELD_COUNT."""
    line_4 = "1,C1$@DOM1,C1,P16"
    res = parse_line(line_4)
    assert isinstance(res, ParseFailure)
    assert res.reason == "WRONG_FIELD_COUNT"
