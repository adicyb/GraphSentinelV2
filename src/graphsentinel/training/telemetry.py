"""Telemetry, provenance, and observability metrics for temporal training pipeline.

Implements Phase 4.3 observability under Decision D4 and Architectural Decision A10.
Tracks streaming throughput, filtering counts, negative collision retries, exhaustion drops,
and resource telemetry without leaking evaluation labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class PipelineTelemetry:
    """Telemetry and observability metrics for the temporal training data pipeline."""

    total_events_read: int = 0
    valid_logon_anchors: int = 0
    skipped_non_logon: int = 0
    skipped_out_of_bounds: int = 0
    skipped_malformed: int = 0
    malformed_reasons: dict[str, int] = field(default_factory=dict)

    # Negative sampling metrics
    attempted_negatives: int = 0
    accepted_negatives: int = 0
    collision_retries: int = 0
    exhaustion_dropped_negatives: int = 0

    # Neighborhood sampling and batch assembly metrics
    subgraphs_sampled: int = 0
    batches_generated: int = 0
    empty_batches_generated: int = 0

    # Temporal watermarks
    first_query_time: float | None = None
    last_query_time: float | None = None

    # Timestamps
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finalized_at_utc: str | None = None

    def record_malformed(self, reason: str) -> None:
        """Record a malformed record occurrence with reason classification."""
        self.skipped_malformed += 1
        self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1

    def finalize(self) -> None:
        """Finalize telemetry recording."""
        self.finalized_at_utc = datetime.now(timezone.utc).isoformat()

    def as_dict(self) -> dict[str, Any]:
        """Convert telemetry to serializable dictionary."""
        return {
            "total_events_read": self.total_events_read,
            "valid_logon_anchors": self.valid_logon_anchors,
            "skipped_non_logon": self.skipped_non_logon,
            "skipped_out_of_bounds": self.skipped_out_of_bounds,
            "skipped_malformed": self.skipped_malformed,
            "malformed_reasons": dict(self.malformed_reasons),
            "attempted_negatives": self.attempted_negatives,
            "accepted_negatives": self.accepted_negatives,
            "collision_retries": self.collision_retries,
            "exhaustion_dropped_negatives": self.exhaustion_dropped_negatives,
            "subgraphs_sampled": self.subgraphs_sampled,
            "batches_generated": self.batches_generated,
            "empty_batches_generated": self.empty_batches_generated,
            "first_query_time": self.first_query_time,
            "last_query_time": self.last_query_time,
            "created_at_utc": self.created_at_utc,
            "finalized_at_utc": self.finalized_at_utc,
        }
