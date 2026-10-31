"""Parser and streaming reader for LANL DNS lookup events (dns.txt.gz)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from graphsentinel.ingestion.base import (
    ParseFailure,
    ValidationReport,
    iter_records,
    parse_non_negative_int,
)
from graphsentinel.ingestion.lanl.records import DnsRecord

DNS_CATEGORICAL_FIELDS: tuple[str, ...] = ()


def parse_line(line: str) -> DnsRecord | ParseFailure:
    """Parse a single comma-separated line of LANL DNS telemetry.

    Expected 3 fields:
        time,src_computer,resolved_computer

    Returns:
        DnsRecord on success, or ParseFailure carrying reason code.
    """
    clean_line = line.rstrip("\r\n")
    if not clean_line:
        return ParseFailure("EMPTY_LINE")

    parts = clean_line.split(",")
    if len(parts) != 3:
        return ParseFailure("WRONG_FIELD_COUNT")

    if any(len(p) == 0 for p in parts):
        return ParseFailure("EMPTY_FIELD")

    t, err = parse_non_negative_int(parts[0])
    if err is not None:
        return ParseFailure(err)

    return DnsRecord(
        time=t,  # type: ignore[arg-type]
        src_computer=parts[1],
        resolved_computer=parts[2],
    )


def iter_dns(
    path: str | Path,
    report: ValidationReport | None = None,
    max_lines: int | None = None,
) -> Iterator[tuple[int, DnsRecord]]:
    """Stream DNS lookup events from a raw or gzipped file.

    Args:
        path: Path to dns.txt.gz or uncompressed DNS text file.
        report: Optional ValidationReport to update. If None, a new report is created.
        max_lines: Optional line processing limit.

    Yields:
        (line_no, DnsRecord) tuples for valid lines.
    """
    rep = report if report is not None else ValidationReport()
    yield from iter_records(
        path=path,
        parse_line=parse_line,
        report=rep,
        max_lines=max_lines,
        categorical_fields=DNS_CATEGORICAL_FIELDS,
    )
