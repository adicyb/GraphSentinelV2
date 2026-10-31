"""Unit tests for validation report and streaming reader base infrastructure (R1-R6)."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.ingestion.base import (  # noqa: E402
    CategoricalTracker,
    ValidationReport,
    iter_records,
)
from graphsentinel.ingestion.lanl.auth import parse_line as parse_auth_line  # noqa: E402
from graphsentinel.ingestion.lanl.records import AuthRecord  # noqa: E402


def test_r1_streaming_reader_and_report_invariants(tmp_path: Path) -> None:
    """R1: 5-line gzip file (3 valid, 1 wrong field count, 1 blank).

    Invariant: parsed + invalid == lines_read == 5.
    Correct reasons and line numbers.
    """
    gz_file = tmp_path / "test_auth_stream.txt.gz"
    content = (
        "1,U1,U1,C1,C2,NTLM,Network,LogOn,Success\n"
        "2,U2,U2,C2,C3,NTLM,Network,LogOn,Success\n"
        "3,U3,U3,C3,C4\n"
        "\n"
        "5,U5,U5,C5,C6,NTLM,Network,LogOn,Success\n"
    )
    with gzip.open(gz_file, "wt", encoding="utf-8") as f:
        f.write(content)

    report = ValidationReport()
    records = list(iter_records(gz_file, parse_auth_line, report=report))

    assert len(records) == 3
    assert report.lines_read == 5
    assert report.parsed == 3
    assert report.invalid == 2
    assert report.parsed + report.invalid == report.lines_read
    assert report.reasons == {"WRONG_FIELD_COUNT": 1, "EMPTY_LINE": 1}

    # Verify line numbers of failures
    wrong_fields = report.examples_per_reason["WRONG_FIELD_COUNT"]
    assert len(wrong_fields) == 1
    assert wrong_fields[0]["line_no"] == 3

    empty_lines = report.examples_per_reason["EMPTY_LINE"]
    assert len(empty_lines) == 1
    assert empty_lines[0]["line_no"] == 4


def test_r2_max_lines_limit(tmp_path: Path) -> None:
    """R2: max_lines=2 on 5-line file halts at exactly lines_read=2."""
    gz_file = tmp_path / "test_auth_stream_limit.txt.gz"
    content = (
        "1,U1,U1,C1,C2,NTLM,Network,LogOn,Success\n"
        "2,U2,U2,C2,C3,NTLM,Network,LogOn,Success\n"
        "3,U3,U3,C3,C4\n"
        "\n"
        "5,U5,U5,C5,C6,NTLM,Network,LogOn,Success\n"
    )
    with gzip.open(gz_file, "wt", encoding="utf-8") as f:
        f.write(content)

    report = ValidationReport()
    records = list(iter_records(gz_file, parse_auth_line, report=report, max_lines=2))

    assert len(records) == 2
    assert report.lines_read == 2
    assert report.parsed == 2
    assert report.invalid == 0
    assert report.parsed + report.invalid == report.lines_read


def test_r3_out_of_order_timestamps() -> None:
    """R3: Timestamps 10, 20, 15 flag is_time_sorted=False and out_of_order_count=1."""
    report = ValidationReport()
    dummy = AuthRecord(10, "U1", "U1", "C1", "C2", "NTLM", "Network", "LogOn", "Success")
    report.record_valid(dummy)

    dummy20 = AuthRecord(20, "U1", "U1", "C1", "C2", "NTLM", "Network", "LogOn", "Success")
    report.record_valid(dummy20)

    dummy15 = AuthRecord(15, "U1", "U1", "C1", "C2", "NTLM", "Network", "LogOn", "Success")
    report.record_valid(dummy15)

    assert report.is_time_sorted is False
    assert report.out_of_order_count == 1


def test_r4_events_per_day_binning() -> None:
    """R4: Timestamps 0, 86399, 86400 bin into day indices {0: 2, 1: 1}."""
    report = ValidationReport()
    report.record_valid(AuthRecord(0, "U", "U", "C", "C", "N", "N", "L", "S"))
    report.record_valid(AuthRecord(86399, "U", "U", "C", "C", "N", "N", "L", "S"))
    report.record_valid(AuthRecord(86400, "U", "U", "C", "C", "N", "N", "L", "S"))

    assert report.events_per_day == {0: 2, 1: 1}


def test_r5_decode_error_resilience(tmp_path: Path) -> None:
    """R5: Invalid UTF-8 bytes count as DECODE_ERROR and reader continues uninterrupted."""
    file_path = tmp_path / "corrupt_utf8.txt"
    raw_bytes = (
        b"1,U1,U1,C1,C2,NTLM,Network,LogOn,Success\n"
        b"\xff\xfe\xfd\n"
        b"2,U2,U2,C2,C3,NTLM,Network,LogOn,Success\n"
    )
    file_path.write_bytes(raw_bytes)

    report = ValidationReport()
    records = list(iter_records(file_path, parse_auth_line, report=report))

    assert len(records) == 2
    assert report.lines_read == 3
    assert report.parsed == 2
    assert report.invalid == 1
    assert report.parsed + report.invalid == report.lines_read
    assert "DECODE_ERROR" in report.reasons
    assert report.reasons["DECODE_ERROR"] == 1


def test_r6_categorical_tracker_cap_and_overflow() -> None:
    """R6: Categorical tracker caps distinct counts at 200 and sets overflow=True."""
    tracker = CategoricalTracker(max_distinct=200)
    for i in range(250):
        tracker.update(f"val_{i}")

    assert len(tracker.counts) == 200
    assert tracker.overflow is True

    # Existing values increment without affecting distinct count
    tracker.update("val_0")
    assert tracker.counts["val_0"] == 2
    assert len(tracker.counts) == 200
