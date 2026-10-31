"""Parser and streaming reader for LANL process execution events (proc.txt.gz)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from graphsentinel.ingestion.base import (
    ParseFailure,
    ValidationReport,
    iter_records,
    parse_non_negative_int,
)
from graphsentinel.ingestion.lanl.records import ProcRecord

PROC_CATEGORICAL_FIELDS: tuple[str, ...] = ("event_type",)


def parse_line(line: str) -> ProcRecord | ParseFailure:
    """Parse a single comma-separated line of LANL process telemetry.

    Expected 5 fields:
        time,user,computer,process,event_type

    event_type must be strictly 'Start' or 'End' (case-sensitive).

    Returns:
        ProcRecord on success, or ParseFailure carrying reason code.
    """
    clean_line = line.rstrip("\r\n")
    if not clean_line:
        return ParseFailure("EMPTY_LINE")

    parts = clean_line.split(",")
    if len(parts) != 5:
        return ParseFailure("WRONG_FIELD_COUNT")

    if any(len(p) == 0 for p in parts):
        return ParseFailure("EMPTY_FIELD")

    t, err = parse_non_negative_int(parts[0])
    if err is not None:
        return ParseFailure(err)

    event_type = parts[4]
    if event_type not in ("Start", "End"):
        return ParseFailure("INVALID_EVENT_TYPE")

    return ProcRecord(
        time=t,  # type: ignore[arg-type]
        user=parts[1],
        computer=parts[2],
        process=parts[3],
        event_type=event_type,
    )


def iter_proc(
    path: str | Path,
    report: ValidationReport | None = None,
    max_lines: int | None = None,
) -> Iterator[tuple[int, ProcRecord]]:
    """Stream process execution events from a raw or gzipped file.

    Args:
        path: Path to proc.txt.gz or uncompressed proc text file.
        report: Optional ValidationReport to update. If None, a new report is created.
        max_lines: Optional line processing limit.

    Yields:
        (line_no, ProcRecord) tuples for valid lines.
    """
    rep = report if report is not None else ValidationReport()
    yield from iter_records(
        path=path,
        parse_line=parse_line,
        report=rep,
        max_lines=max_lines,
        categorical_fields=PROC_CATEGORICAL_FIELDS,
    )
