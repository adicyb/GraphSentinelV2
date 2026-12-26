"""Unit tests for TrainingAnchor and AnchorExtractor.

Tests Phase 4.3 anchor construction:
- Event identity preservation.
- Entity interning into tracker without edge commit.
- Triple properties and provenance tokens.
- Strict label isolation.
- Batch extraction.
"""

from __future__ import annotations

from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor


def _make_auth_event(
    time: int = 100,
    user: str = "U10@DOM1",
    src: str = "C1000",
    dst: str = "C2000",
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    result: str = "Success",
) -> AuthEvent:
    return AuthEvent(
        time=time,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type=auth_type,
        logon_type=logon_type,
        orientation="LogOn",
        result=result,
    )


def test_anchor_extraction_and_identity_preservation() -> None:
    """AnchorExtractor preserves event fields, timestamp, and constructs canonical event_id."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    event = _make_auth_event(time=500, user="U42@DOM1", src="C101", dst="C202")
    anchor = extractor.extract(event, line_no=42)

    assert isinstance(anchor, TrainingAnchor)
    assert anchor.query_time == 500.0
    assert anchor.user == "U42@DOM1"
    assert anchor.src_host == "C101"
    assert anchor.dst_host == "C202"
    assert anchor.line_no == 42
    assert anchor.auth_type == "Kerberos"
    assert anchor.logon_type == "Network"
    assert anchor.result == "Success"
    assert "U42@DOM1" in anchor.event_id
    assert "C101" in anchor.event_id
    assert "C202" in anchor.event_id
    assert "42" in anchor.event_id


def test_entity_interning_consistency() -> None:
    """Extractor interns entities consistently into tracker indexer."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    ev1 = _make_auth_event(time=10, user="U1@DOM1", src="C100", dst="C200")
    ev2 = _make_auth_event(time=20, user="U1@DOM1", src="C100", dst="C300")

    a1 = extractor.extract(ev1)
    a2 = extractor.extract(ev2)

    # Identical entities get identical integer IDs
    assert a1.user_id == a2.user_id
    assert a1.src_host_id == a2.src_host_id
    # Different destination host gets different ID
    assert a1.dst_host_id != a2.dst_host_id

    # Verify triple representations
    assert a1.triple == (a1.user_id, a1.src_host_id, a1.dst_host_id)
    assert a1.raw_triple == ("U1@DOM1", "C100", "C200")


def test_batch_anchor_extraction() -> None:
    """Batch extraction produces matching sequence of TrainingAnchor objects."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    events = [
        (1, _make_auth_event(time=10, user="U1@DOM1")),
        (2, _make_auth_event(time=10, user="U2@DOM1")),
    ]

    anchors = extractor.extract_batch(events)
    assert len(anchors) == 2
    assert anchors[0].line_no == 1
    assert anchors[1].line_no == 2
    assert anchors[0].user == "U1@DOM1"
    assert anchors[1].user == "U2@DOM1"


def test_label_isolation_zero_label_contamination() -> None:
    """TrainingAnchor must contain zero Red Team label attributes."""
    tracker = TemporalGraphTracker()
    extractor = AnchorExtractor(tracker)

    event = _make_auth_event()
    anchor = extractor.extract(event)

    # TrainingAnchor must not have label fields
    forbidden_fields = {"is_redteam", "redteam", "label", "is_compromised", "target"}
    for field_name in forbidden_fields:
        assert not hasattr(anchor, field_name)
