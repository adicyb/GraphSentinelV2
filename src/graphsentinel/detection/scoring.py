"""Canonical event-level scoring structures and alignment for lateral movement detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent, SecurityEvent
from graphsentinel.utils.chronological import get_split_partition, time_to_day


@dataclass(frozen=True, slots=True)
class ScoredEvent:
    """Standardized event-level detection score output.

    Aligned strictly with the primary evaluation event key (Decision D1 / Rule L1):
    (time, src_user, src_computer, dst_computer).

    Attributes:
        time: Dataset-relative integer seconds.
        src_user: Account initiating authentication.
        src_computer: Originating host machine.
        dst_computer: Destination host machine.
        model_name: Name of scoring model (e.g., 'FirstSeenEdge', 'IsolationForest').
        score: Model anomaly score.
        score_direction: Convention string ('higher_is_more_anomalous').
        split: Chronological evaluation split (TRAIN, VAL, TEST).
        day_index: 0-based calendar day index floor(time / 86400).
        modality_mask: Tuple indicator for active modalities (has_auth, has_flow, has_proc).
        event_id: Unique event identifier string.
    """

    time: int
    src_user: str
    src_computer: str
    dst_computer: str
    model_name: str
    score: float
    score_direction: str
    split: SplitPartition
    day_index: int
    modality_mask: tuple[int, int, int]
    event_id: str

    @property
    def primary_key(self) -> tuple[int, str, str, str]:
        """Return the primary evaluation key tuple."""
        return (self.time, self.src_user, self.src_computer, self.dst_computer)

    @property
    def sort_key(self) -> tuple[float, int, str, str, str, str]:
        """Return the canonical deterministic sorting key for event ranking.

        Primary:
            Anomaly score descending (negated so higher anomaly score comes first).
        Deterministic secondary tie-breakers:
            1. time: integer timestamp ascending (chronological precedence).
            2. src_user: authenticating user string ascending (lexicographical).
            3. src_computer: originating computer string ascending (lexicographical).
            4. dst_computer: destination computer string ascending (lexicographical).
            5. event_id: unique event identifier string ascending (lexicographical).
        """
        return (
            -self.score,
            self.time,
            self.src_user,
            self.src_computer,
            self.dst_computer,
            self.event_id,
        )

    @classmethod
    def from_event(
        cls,
        event: AuthEvent | SecurityEvent,
        model_name: str,
        score: float,
        score_direction: str = "higher_is_more_anomalous",
        modality_mask: tuple[int, int, int] = (1, 0, 0),
        event_id: str | None = None,
    ) -> ScoredEvent:
        """Create ScoredEvent from AuthEvent or SecurityEvent with anomaly score."""
        auth = event.auth if isinstance(event, SecurityEvent) else event
        if auth is None:
            raise ValueError("Event does not contain valid authentication telemetry")

        t = auth.time
        split = get_split_partition(t)
        day_idx = time_to_day(t)
        eid = (
            event_id
            or f"{model_name}_{t}_{auth.src_user}_{auth.src_computer}_{auth.dst_computer}"
        )

        return cls(
            time=t,
            src_user=auth.src_user,
            src_computer=auth.src_computer,
            dst_computer=auth.dst_computer,
            model_name=model_name,
            score=float(score),
            score_direction=score_direction,
            split=split,
            day_index=day_idx,
            modality_mask=modality_mask,
            event_id=eid,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert ScoredEvent to dictionary representation."""
        return {
            "time": self.time,
            "src_user": self.src_user,
            "src_computer": self.src_computer,
            "dst_computer": self.dst_computer,
            "model_name": self.model_name,
            "score": self.score,
            "score_direction": self.score_direction,
            "split": self.split.name,
            "day_index": self.day_index,
            "modality_mask": list(self.modality_mask),
            "event_id": self.event_id,
        }


def scored_event_sort_key(
    event: ScoredEvent,
) -> tuple[float, int, str, str, str, str]:
    """Return the canonical deterministic sorting key for a ScoredEvent."""
    return event.sort_key
