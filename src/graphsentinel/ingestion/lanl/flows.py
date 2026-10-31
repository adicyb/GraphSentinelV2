"""Parser and streaming reader for LANL network flow records (flows.txt.gz)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from graphsentinel.ingestion.base import (
    ParseFailure,
    ValidationReport,
    iter_records,
    parse_non_negative_int,
)
from graphsentinel.ingestion.lanl.records import FlowRecord

FLOWS_CATEGORICAL_FIELDS: tuple[str, ...] = ("protocol",)


def parse_line(line: str) -> FlowRecord | ParseFailure:
    """Parse a single comma-separated line of LANL network flow telemetry.

    Expected 9 fields:
        time,duration,src_computer,src_port,dst_computer,dst_port,protocol,packet_count,byte_count

    Ports are strictly preserved as strings (e.g. '389', 'N10451').

    Returns:
        FlowRecord on success, or ParseFailure carrying reason code.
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

    duration, err = parse_non_negative_int(parts[1])
    if err is not None:
        return ParseFailure(err)

    protocol, err = parse_non_negative_int(parts[6])
    if err is not None:
        return ParseFailure(err)

    packet_count, err = parse_non_negative_int(parts[7])
    if err is not None:
        return ParseFailure(err)

    byte_count, err = parse_non_negative_int(parts[8])
    if err is not None:
        return ParseFailure(err)

    return FlowRecord(
        time=t,  # type: ignore[arg-type]
        duration=duration,  # type: ignore[arg-type]
        src_computer=parts[2],
        src_port=parts[3],
        dst_computer=parts[4],
        dst_port=parts[5],
        protocol=protocol,  # type: ignore[arg-type]
        packet_count=packet_count,  # type: ignore[arg-type]
        byte_count=byte_count,  # type: ignore[arg-type]
    )


def iter_flows(
    path: str | Path,
    report: ValidationReport | None = None,
    max_lines: int | None = None,
) -> Iterator[tuple[int, FlowRecord]]:
    """Stream network flow events from a raw or gzipped file.

    Args:
        path: Path to flows.txt.gz or uncompressed flow text file.
        report: Optional ValidationReport to update. If None, a new report is created.
        max_lines: Optional line processing limit.

    Yields:
        (line_no, FlowRecord) tuples for valid lines.
    """
    rep = report if report is not None else ValidationReport()
    yield from iter_records(
        path=path,
        parse_line=parse_line,
        report=rep,
        max_lines=max_lines,
        categorical_fields=FLOWS_CATEGORICAL_FIELDS,
    )
