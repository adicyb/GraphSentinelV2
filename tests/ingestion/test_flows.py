"""Unit tests for LANL network flow telemetry parsing (F1-F3)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ParseFailure  # noqa: E402
from graphsentinel.ingestion.lanl.flows import parse_line  # noqa: E402
from graphsentinel.ingestion.lanl.records import FlowRecord  # noqa: E402


def test_f1_valid_flow_parsing() -> None:
    """F1: Parses flow line with ports as str, protocol as int, byte_count as int."""
    line = "1,0,C1065,389,C3799,N10451,6,10,5323"
    rec = parse_line(line)
    assert isinstance(rec, FlowRecord)
    assert rec.time == 1
    assert rec.duration == 0
    assert rec.src_computer == "C1065"
    assert rec.src_port == "389"
    assert rec.dst_computer == "C3799"
    assert rec.dst_port == "N10451"
    assert rec.protocol == 6
    assert rec.packet_count == 10
    assert rec.byte_count == 5323


def test_f2_alphanumeric_port_parsing() -> None:
    """F2: String port identifiers like 'N1136' are preserved as strings."""
    line = "1,0,C1423,N1136,C1707,N1,6,5,847"
    rec = parse_line(line)
    assert isinstance(rec, FlowRecord)
    assert rec.src_port == "N1136"
    assert rec.dst_port == "N1"


def test_f3_packet_count_validation() -> None:
    """F3: Non-integer packet count returns NON_INTEGER_FIELD."""
    line = "1,0,C1065,389,C3799,N10451,6,bad_packets,5323"
    res = parse_line(line)
    assert isinstance(res, ParseFailure)
    assert res.reason == "NON_INTEGER_FIELD"
