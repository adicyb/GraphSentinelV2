"""Training anchor extraction and representation for contrastive GNN learning.

Implements Phase 4.3 anchor construction under Architectural Decision A10:
- Represents observed authentication events e = (t, u, s, d) as contrastive anchors.
- Quarantines anchors strictly from Red Team labels (Rule L1 / Decision D4).
- Maps entity strings to interned tracker integer IDs.
- Preserves unique event identity and causal provenance tokens.
- Guarantees the query event itself is not in its own pre-query historical context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.events import AuthEvent


@dataclass(frozen=True, slots=True)
class TrainingAnchor:
    """Immutable observed authentication event anchor for contrastive GNN training.

    Attributes:
        query_time: Event evaluation timestamp t in dataset-relative seconds.
        user: Raw initiating user identity string.
        src_host: Raw source workstation computer string.
        dst_host: Raw destination host computer string.
        user_id: Interned integer user entity ID.
        src_host_id: Interned integer source host entity ID.
        dst_host_id: Interned integer destination host entity ID.
        event_id: Deterministic canonical event identifier.
        line_no: Telemetry source line number.
        auth_type: Authentication protocol/package (e.g. 'Kerberos', 'NTLM', '?').
        logon_type: Windows logon type (e.g. 'Network', 'Interactive', '?').
        result: Outcome ('Success' or 'Fail').
        provenance: Associated metadata tokens.
    """

    query_time: float
    user: str
    src_host: str
    dst_host: str
    user_id: int
    src_host_id: int
    dst_host_id: int
    event_id: str
    line_no: int | None = None
    auth_type: str = "?"
    logon_type: str = "?"
    result: str = "Success"
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def triple(self) -> tuple[int, int, int]:
        """Return canonical (user_id, src_host_id, dst_host_id) integer tuple."""
        return (self.user_id, self.src_host_id, self.dst_host_id)

    @property
    def raw_triple(self) -> tuple[str, str, str]:
        """Return canonical (user, src_host, dst_host) raw string tuple."""
        return (self.user, self.src_host, self.dst_host)


class AnchorExtractor:
    """Extracts and validates TrainingAnchor instances from raw chronological events."""

    def __init__(self, tracker: TemporalGraphTracker) -> None:
        """Initialize extractor with reference to tracker for entity interning."""
        self.tracker = tracker

    def extract(self, event: AuthEvent, line_no: int | None = None) -> TrainingAnchor:
        """Extract a TrainingAnchor from an AuthEvent.

        Interns entities into tracker.indexer without committing edges.
        """
        user_str = event.src_user
        src_str = event.src_computer
        dst_str = event.dst_computer
        t = float(event.time)

        # Intern entities
        user_id = self.tracker.indexer.intern_user(user_str)
        src_id = self.tracker.indexer.intern_host(src_str)
        dst_id = self.tracker.indexer.intern_host(dst_str)

        line_suffix = f"_{line_no}" if line_no is not None else ""
        event_id = f"auth_{int(t)}_{user_str}_{src_str}_{dst_str}{line_suffix}"

        return TrainingAnchor(
            query_time=t,
            user=user_str,
            src_host=src_str,
            dst_host=dst_str,
            user_id=user_id,
            src_host_id=src_id,
            dst_host_id=dst_id,
            event_id=event_id,
            line_no=line_no,
            auth_type=event.auth_type,
            logon_type=event.logon_type,
            result=event.result,
            provenance={
                "tracker_instance_id": self.tracker.tracker_instance_id,
                "committed_generation": self.tracker.committed_generation,
            },
        )

    def extract_batch(
        self,
        events: list[tuple[int, AuthEvent]] | list[AuthEvent],
    ) -> list[TrainingAnchor]:
        """Extract anchors for a list of events."""
        anchors: list[TrainingAnchor] = []
        for item in events:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], AuthEvent):
                line_no, ev = item
                anchors.append(self.extract(ev, line_no=line_no))
            elif isinstance(item, AuthEvent):
                anchors.append(self.extract(item))
            else:
                raise TypeError(
                    f"Expected AuthEvent or (line_no, AuthEvent), got {type(item).__name__}"
                )
        return anchors
