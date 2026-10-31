"""Parser and streaming reader for LANL authentication telemetry (auth.txt.gz)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from graphsentinel.ingestion.base import (
    ParseFailure,
    ValidationReport,
    iter_records,
    parse_non_negative_int,
)
from graphsentinel.ingestion.lanl.records import AuthRecord

AUTH_CATEGORICAL_FIELDS: tuple[str, ...] = ("auth_type", "logon_type", "orientation", "result")


def parse_line(line: str) -> AuthRecord | ParseFailure:
    """Parse a single comma-separated line of LANL authentication telemetry.

    Expected 9 fields:
        time,src_user,dst_user,src_computer,dst_computer,auth_type,logon_type,orientation,result

    Returns:
        AuthRecord on success, or ParseFailure carrying reason code.
    """
    clean_line = line.rstrip("\r\n")
    if not clean_line:
        return ParseFailure("EMPTY_LINE")

    parts = clean_line.split(",")
    if len(parts) != 9:
        return ParseFailure("WRONG_FIELD_COUNT")

    if any(len(p) == 0 for p in parts):
        return ParseFailure("EMPTY_FIELD")

    t, err = parse_non_negative_int(parts[0])
    if err is not None:
        return ParseFailure(err)

    return AuthRecord(
        time=t,  # type: ignore[arg-type]
        src_user=parts[1],
        dst_user=parts[2],
        src_computer=parts[3],
        dst_computer=parts[4],
        auth_type=parts[5],
        logon_type=parts[6],
        orientation=parts[7],
        result=parts[8],
    )


def iter_auth(
    path: str | Path,
    report: ValidationReport | None = None,
    max_lines: int | None = None,
) -> Iterator[tuple[int, AuthRecord]]:
    """Stream authentication events from a raw or gzipped file.

    Args:
        path: Path to auth.txt.gz or uncompressed auth text file.
        report: Optional ValidationReport to update. If None, a new report is created.
        max_lines: Optional line processing limit.

    Yields:
        (line_no, AuthRecord) tuples for valid lines.
    """
    rep = report if report is not None else ValidationReport()
    yield from iter_records(
        path=path,
        parse_line=parse_line,
        report=rep,
        max_lines=max_lines,
        categorical_fields=AUTH_CATEGORICAL_FIELDS,
    )
