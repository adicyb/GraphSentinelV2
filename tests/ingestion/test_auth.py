"""Unit tests for LANL authentication telemetry parsing (A1-A6)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import ParseFailure  # noqa: E402
from graphsentinel.ingestion.lanl.auth import parse_line  # noqa: E402
from graphsentinel.ingestion.lanl.records import AuthRecord  # noqa: E402


def test_a1_valid_auth_parsing() -> None:
    """A1: Parses standard authentication line; auth_type 'NTLM', orientation 'LogOn'."""
    line = "1,ANONYMOUS LOGON@C586,ANONYMOUS LOGON@C586,C1250,C586,NTLM,Network,LogOn,Success"
    record = parse_line(line)
    assert isinstance(record, AuthRecord)
    assert record.time == 1
    assert record.src_user == "ANONYMOUS LOGON@C586"
    assert record.dst_user == "ANONYMOUS LOGON@C586"
    assert record.src_computer == "C1250"
    assert record.dst_computer == "C586"
    assert record.auth_type == "NTLM"
    assert record.logon_type == "Network"
    assert record.orientation == "LogOn"
    assert record.result == "Success"


def test_a2_question_mark_preserved() -> None:
    """A2: Value '?' is a legitimate unknown value and preserved exactly."""
    line = "1,ANONYMOUS LOGON@C586,ANONYMOUS LOGON@C586,C586,C586,?,Network,LogOff,Success"
    record = parse_line(line)
    assert isinstance(record, AuthRecord)
    assert record.auth_type == "?"


def test_a3_field_counts() -> None:
    """A3: 8 fields -> WRONG_FIELD_COUNT; 10 fields -> WRONG_FIELD_COUNT."""
    line_8 = "1,U1,U1,C1,C2,NTLM,Network,LogOn"
    res_8 = parse_line(line_8)
    assert isinstance(res_8, ParseFailure)
    assert res_8.reason == "WRONG_FIELD_COUNT"

    line_10 = "1,U1,U1,C1,C2,NTLM,Network,LogOn,Success,Extra"
    res_10 = parse_line(line_10)
    assert isinstance(res_10, ParseFailure)
    assert res_10.reason == "WRONG_FIELD_COUNT"


def test_a4_time_validation() -> None:
    """A4: Non-integer time, negative time, and floating point strings fail properly."""
    res_abc = parse_line("abc,U1,U1,C1,C2,NTLM,Network,LogOn,Success")
    assert isinstance(res_abc, ParseFailure)
    assert res_abc.reason == "NON_INTEGER_FIELD"

    res_neg = parse_line("-5,U1,U1,C1,C2,NTLM,Network,LogOn,Success")
    assert isinstance(res_neg, ParseFailure)
    assert res_neg.reason == "NEGATIVE_VALUE"

    res_float = parse_line("1.5,U1,U1,C1,C2,NTLM,Network,LogOn,Success")
    assert isinstance(res_float, ParseFailure)
    assert res_float.reason == "NON_INTEGER_FIELD"


def test_a5_empty_field() -> None:
    """A5: Empty destination computer returns EMPTY_FIELD."""
    line = "1,U1,U1,C1,,NTLM,Network,LogOn,Success"
    res = parse_line(line)
    assert isinstance(res, ParseFailure)
    assert res.reason == "EMPTY_FIELD"


def test_a6_crlf_handling() -> None:
    """A6: Line ending in '\\r\\n' parses identically to '\\n'."""
    line_lf = "1,U1,U1,C1,C2,NTLM,Network,LogOn,Success\n"
    line_crlf = "1,U1,U1,C1,C2,NTLM,Network,LogOn,Success\r\n"
    rec_lf = parse_line(line_lf)
    rec_crlf = parse_line(line_crlf)
    assert isinstance(rec_lf, AuthRecord)
    assert isinstance(rec_crlf, AuthRecord)
    assert rec_lf == rec_crlf
