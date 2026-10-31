"""Unit tests for LANL DNS lookup telemetry parsing (D1-D2)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ParseFailure  # noqa: E402
from graphsentinel.ingestion.lanl.dns import parse_line  # noqa: E402
from graphsentinel.ingestion.lanl.records import DnsRecord  # noqa: E402


def test_d1_valid_dns_parsing() -> None:
    """D1: Parses 3-field DNS line correctly."""
    line = "2,C4653,C5030"
    rec = parse_line(line)
    assert isinstance(rec, DnsRecord)
    assert rec.time == 2
    assert rec.src_computer == "C4653"
    assert rec.resolved_computer == "C5030"


def test_d2_wrong_field_count() -> None:
    """D2: 2-field DNS line returns WRONG_FIELD_COUNT."""
    line_2 = "2,C4653"
    res = parse_line(line_2)
    assert isinstance(res, ParseFailure)
    assert res.reason == "WRONG_FIELD_COUNT"
