"""Abstract base classes and streaming validation infrastructure for telemetry parsers."""

from __future__ import annotations

import gzip
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ParseFailure:
    """Represents a parsing failure with an explicit diagnostic reason code."""

    reason: str


@dataclass
class CategoricalTracker:
    """Tracks categorical value distributions capped at 200 distinct values."""

    counts: Counter[str] = field(default_factory=Counter)
    overflow: bool = False
    max_distinct: int = 200

    def update(self, value: str) -> None:
        """Increment count for value, enforcing the 200 distinct values cap."""
        if value in self.counts:
            self.counts[value] += 1
        else:
            if len(self.counts) < self.max_distinct:
                self.counts[value] = 1
            else:
                self.overflow = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize tracker to dictionary."""
        return {
            "counts": dict(self.counts),
            "overflow": self.overflow,
            "distinct_count": len(self.counts),
        }


@dataclass
class ValidationReport:
    """Validation report tracking telemetry ingestion quality, timing, and anomalies.

    Maintains the strict structural invariant: parsed + invalid == lines_read.
    """

    lines_read: int = 0
    parsed: int = 0
    invalid: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    examples_per_reason: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    min_time: int | None = None
    max_time: int | None = None
    is_time_sorted: bool = True
    out_of_order_count: int = 0
    events_per_day: dict[int, int] = field(default_factory=dict)
    categorical: dict[str, CategoricalTracker] = field(default_factory=dict)
    _prev_time: int | None = field(default=None, repr=False)

    def record_failure(self, line_no: int, reason: str, raw_line: str) -> None:
        """Record a line parsing failure while preserving the invariant."""
        self.lines_read += 1
        self.invalid += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

        if reason not in self.examples_per_reason:
            self.examples_per_reason[reason] = []
        if len(self.examples_per_reason[reason]) < 10:
            cleaned_raw = raw_line.rstrip("\r\n")
            self.examples_per_reason[reason].append({
                "line_no": line_no,
                "raw": cleaned_raw[:200],
            })

    def record_valid(
        self,
        record: Any,
        categorical_fields: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Record a successfully parsed record and update metrics."""
        self.lines_read += 1
        self.parsed += 1

        t = record.time
        if self.min_time is None or t < self.min_time:
            self.min_time = t
        if self.max_time is None or t > self.max_time:
            self.max_time = t

        if self._prev_time is not None and t < self._prev_time:
            self.is_time_sorted = False
            self.out_of_order_count += 1
        self._prev_time = t

        day_idx = t // 86400
        self.events_per_day[day_idx] = self.events_per_day.get(day_idx, 0) + 1

        for field_name in categorical_fields:
            if field_name not in self.categorical:
                self.categorical[field_name] = CategoricalTracker()
            val = getattr(record, field_name)
            self.categorical[field_name].update(str(val))

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation report to JSON-compatible dictionary."""
        parse_rate = (self.parsed / self.lines_read) if self.lines_read > 0 else 0.0
        time_span = (
            (self.max_time - self.min_time)
            if (self.min_time is not None and self.max_time is not None)
            else None
        )
        return {
            "lines_read": self.lines_read,
            "parsed": self.parsed,
            "invalid": self.invalid,
            "parse_rate": parse_rate,
            "invariant_holds": (self.parsed + self.invalid == self.lines_read),
            "reasons": dict(self.reasons),
            "examples_per_reason": self.examples_per_reason,
            "min_time": self.min_time,
            "max_time": self.max_time,
            "time_span_seconds": time_span,
            "min_time_days": (self.min_time / 86400.0) if self.min_time is not None else None,
            "max_time_days": (self.max_time / 86400.0) if self.max_time is not None else None,
            "is_time_sorted": self.is_time_sorted,
            "out_of_order_count": self.out_of_order_count,
            "events_per_day": {str(k): v for k, v in sorted(self.events_per_day.items())},
            "categorical": {k: tracker.to_dict() for k, tracker in self.categorical.items()},
        }


def parse_non_negative_int(val: str) -> tuple[int | None, str | None]:
    """Parse base-10 non-negative integer.

    Returns:
        (parsed_int, None) on success.
        (None, "NEGATIVE_VALUE") if value is a negative integer.
        (None, "EMPTY_FIELD") if value is empty string.
        (None, "NON_INTEGER_FIELD") if value is non-integer or malformed format
        (e.g., '1.5', '+1', ' 1', '1e3', 'abc').
    """
    if not val:
        return None, "EMPTY_FIELD"
    if val.startswith("-"):
        rest = val[1:]
        if rest.isdigit() and all("0" <= c <= "9" for c in rest) and len(rest) > 0:
            return None, "NEGATIVE_VALUE"
        return None, "NON_INTEGER_FIELD"
    if all("0" <= c <= "9" for c in val):
        return int(val), None
    return None, "NON_INTEGER_FIELD"


def iter_records(
    path: str | Path,
    parse_line: Callable[[str], Any | ParseFailure],
    report: ValidationReport,
    max_lines: int | None = None,
    categorical_fields: tuple[str, ...] | list[str] = (),
) -> Iterator[tuple[int, Any]]:
    """Stream a .gz or plain text file line by line, updating the validation report.

    Args:
        path: Path to dataset file.
        parse_line: Pure parsing function converting line string to record or ParseFailure.
        report: ValidationReport instance updated for every read line.
        max_lines: Optional maximum lines to process before halting.
        categorical_fields: Sequence of record field names to track in the report.

    Yields:
        (line_no, record) tuples for successfully parsed lines (line_no is 1-based).
    """
    path_obj = Path(path)
    opener = gzip.open if str(path_obj).endswith(".gz") else open

    with opener(path_obj, "rb") as f:
        for line_no, raw_bytes in enumerate(f, start=1):
            if max_lines is not None and report.lines_read >= max_lines:
                break

            try:
                raw_str = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_repr = raw_bytes.decode("latin-1", errors="replace")
                report.record_failure(line_no, "DECODE_ERROR", raw_repr)
                continue

            line = raw_str.rstrip("\r\n")
            if not line:
                report.record_failure(line_no, "EMPTY_LINE", raw_str)
                continue

            result = parse_line(line)
            if isinstance(result, ParseFailure):
                report.record_failure(line_no, result.reason, raw_str)
            else:
                report.record_valid(result, categorical_fields=categorical_fields)
                yield line_no, result
