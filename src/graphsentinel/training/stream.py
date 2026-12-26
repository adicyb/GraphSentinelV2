"""Memory-efficient chronological stream reader for training authentication events.

Implements Phase 4.3 streaming reader under Decision D4 and Decision C1:
- Enforces strict D4 partition boundaries: Training window [0, 691200) seconds.
- Halts stream immediately when timestamp reaches or exceeds TRAIN_END_TIME (691,200s).
- Filters for eligible authentication LOGON events (orientation == "LogOn") under Decision C1.
- Strict chronological monotonicity validation: raises ValueError on backwards timestamps.
- Explicit schema validation and non-silent malformed record telemetry.
- Strict label quarantine: zero import, reference, or access to Red Team labels.
- Bounded memory footprint: streams line-by-line without accumulating all events into RAM.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graphsentinel.ingestion.lanl.auth import iter_auth, parse_line
from graphsentinel.ingestion.lanl.records import AuthRecord
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import (
    TRAIN_END_TIME,
    TRAIN_START_TIME,
)


@dataclass
class StreamMetrics:
    """Telemetry counters for streaming chronological training event reader."""

    total_records_read: int = 0
    valid_logon_events: int = 0
    skipped_non_logon: int = 0
    skipped_out_of_bounds: int = 0
    skipped_malformed: int = 0
    malformed_reasons: dict[str, int] = field(default_factory=dict)
    stopped_at_d4_boundary: bool = False
    first_observed_time: int | None = None
    last_observed_time: int | None = None

    def record_malformed(self, reason: str) -> None:
        """Record a malformed record occurrence with reason classification."""
        self.skipped_malformed += 1
        self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_records_read": self.total_records_read,
            "valid_logon_events": self.valid_logon_events,
            "skipped_non_logon": self.skipped_non_logon,
            "skipped_out_of_bounds": self.skipped_out_of_bounds,
            "skipped_malformed": self.skipped_malformed,
            "malformed_reasons": dict(self.malformed_reasons),
            "stopped_at_d4_boundary": self.stopped_at_d4_boundary,
            "first_observed_time": self.first_observed_time,
            "last_observed_time": self.last_observed_time,
        }


class ChronologicalEventIterator:
    """Memory-efficient streaming iterator over chronological authentication events.

    Guarantees strict D4 boundary compliance, chronological monotonicity, schema validation,
    and complete isolation from Red Team labels.
    """

    def __init__(
        self,
        source: str | Path | Iterable[Any],
        min_time: int = TRAIN_START_TIME,
        max_time: int = TRAIN_END_TIME,
        enforce_chronological: bool = True,
        max_events: int | None = None,
    ) -> None:
        """Initialize chronological event iterator.

        Args:
            source: Path to auth.txt / auth.txt.gz file, or an iterable of records/events.
            min_time: Minimum eligible timestamp in dataset-relative seconds (inclusive).
            max_time: Maximum eligible timestamp in dataset-relative seconds (exclusive).
            enforce_chronological: Whether to assert non-decreasing timestamps.
            max_events: Optional ceiling on total valid events yielded.
        """
        self.source = source
        self.min_time = int(min_time)
        self.max_time = int(max_time)
        self.enforce_chronological = enforce_chronological
        self.max_events = int(max_events) if max_events is not None else None
        self.metrics = StreamMetrics()

    def _raw_record_generator(self) -> Iterator[tuple[int, AuthRecord | AuthEvent | str]]:
        """Yield raw items paired with 1-based line or sequence index."""
        if isinstance(self.source, (str, Path)):
            # File path: stream from iter_auth
            for line_no, record in iter_auth(self.source):
                yield line_no, record
        else:
            # In-memory iterable (for synthetic testing)
            for idx, item in enumerate(self.source, start=1):
                yield idx, item

    def __iter__(self) -> Iterator[tuple[int, AuthEvent]]:
        """Stream valid chronological AuthEvent instances.

        Yields:
            (line_no, AuthEvent) tuples.
        """
        prev_time = -1
        events_yielded = 0

        for line_no, raw_item in self._raw_record_generator():
            self.metrics.total_records_read += 1

            # 1. Parse into AuthEvent
            event: AuthEvent | None = None

            if isinstance(raw_item, AuthEvent):
                event = raw_item
            elif isinstance(raw_item, AuthRecord):
                event = AuthEvent.from_record(raw_item)
            elif isinstance(raw_item, str):
                parsed = parse_line(raw_item)
                if isinstance(parsed, AuthRecord):
                    event = AuthEvent.from_record(parsed)
                else:
                    self.metrics.record_malformed(f"PARSE_FAILURE_{parsed.reason}")
                    continue
            else:
                self.metrics.record_malformed(f"INVALID_TYPE_{type(raw_item).__name__}")
                continue

            # 2. Schema validation: non-empty entities
            if (
                not event.src_user
                or not event.src_computer
                or not event.dst_computer
                or event.time < 0
            ):
                self.metrics.record_malformed("INVALID_SCHEMA_FIELDS")
                continue

            t = event.time

            # 3. Chronological monotonicity check
            if prev_time >= 0 and t < prev_time:
                if self.enforce_chronological:
                    raise ValueError(
                        f"Chronological regression detected at line {line_no}: "
                        f"current timestamp {t} < previous timestamp {prev_time}."
                    )
                else:
                    self.metrics.record_malformed("CHRONOLOGICAL_REGRESSION")
                    continue

            # 4. Enforce D4 upper boundary: [0, TRAIN_END_TIME)
            if t >= self.max_time:
                self.metrics.stopped_at_d4_boundary = True
                break

            # 5. Enforce lower boundary
            if t < self.min_time:
                self.metrics.skipped_out_of_bounds += 1
                continue

            prev_time = t

            if self.metrics.first_observed_time is None:
                self.metrics.first_observed_time = t
            self.metrics.last_observed_time = t

            # 6. Candidate eligibility filter (Decision C1): LogOn orientation only
            if not event.is_logon:
                self.metrics.skipped_non_logon += 1
                continue

            self.metrics.valid_logon_events += 1
            events_yielded += 1

            yield line_no, event

            if self.max_events is not None and events_yielded >= self.max_events:
                break

    def iter_timestamp_batches(
        self,
        max_batch_size: int | None = None,
    ) -> Iterator[tuple[float, list[tuple[int, AuthEvent]], bool]]:
        """Stream events grouped by exact integer timestamp.

        Implements Atomic Timestamp-Batch Causality semantics:
        Yields all eligible events occurring at second t before moving to second t+1.
        If a timestamp has more events than max_batch_size, yields consecutive micro-batches
        at timestamp t, with is_last_for_timestamp indicating when timestamp t is complete.

        Yields:
            (timestamp, batch_events, is_last_for_timestamp)
        """
        current_t: int | None = None
        current_events: list[tuple[int, AuthEvent]] = []

        for line_no, event in self:
            t = event.time
            if current_t is None:
                current_t = t

            if t == current_t:
                current_events.append((line_no, event))
            else:
                # Flush previous timestamp in chunks of max_batch_size
                if current_events:
                    n = len(current_events)
                    chunk_size = (
                        max_batch_size
                        if (max_batch_size is not None and max_batch_size > 0)
                        else n
                    )
                    for start_idx in range(0, n, chunk_size):
                        chunk = current_events[start_idx : start_idx + chunk_size]
                        is_last = (start_idx + len(chunk) == n)
                        yield float(current_t), chunk, is_last
                current_t = t
                current_events = [(line_no, event)]

        # Flush final timestamp
        if current_t is not None and current_events:
            n = len(current_events)
            chunk_size = (
                max_batch_size
                if (max_batch_size is not None and max_batch_size > 0)
                else n
            )
            for start_idx in range(0, n, chunk_size):
                chunk = current_events[start_idx : start_idx + chunk_size]
                is_last = (start_idx + len(chunk) == n)
                yield float(current_t), chunk, is_last
