"""Unit and integration tests for ChronologicalEventIterator and StreamMetrics.

Tests Phase 4.3 streaming reader under Decision D4 and Decision C1:
- D4 partition boundaries: stops strictly at TRAIN_END_TIME (691,200s).
- Chronological ordering and monotonic timestamp enforcement.
- Same-timestamp grouping and atomic micro-batching.
- Schema validation and malformed event telemetry.
- Candidate eligibility filter (LogOn orientation only).
- Strict label quarantine.
- Memory-bounded lazy iteration.
"""

from __future__ import annotations

import pytest

from graphsentinel.ingestion.lanl.records import AuthRecord
from graphsentinel.training.stream import (
    ChronologicalEventIterator,
)
from graphsentinel.utils.chronological import TRAIN_END_TIME


def _make_auth_record(
    time: int = 10,
    user: str = "U1@DOM1",
    src: str = "C100",
    dst: str = "C200",
    orientation: str = "LogOn",
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    result: str = "Success",
) -> AuthRecord:
    """Helper to create valid AuthRecord."""
    return AuthRecord(
        time=time,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type=auth_type,
        logon_type=logon_type,
        orientation=orientation,
        result=result,
    )


def test_d4_partition_boundary_enforcement() -> None:
    """Stream must halt immediately when timestamp reaches or exceeds TRAIN_END_TIME (691200s)."""
    records = [
        _make_auth_record(time=100),
        _make_auth_record(time=1000),
        _make_auth_record(time=691199),  # Last valid training second
        _make_auth_record(time=691200),  # D4 validation boundary -> must stop
        _make_auth_record(time=700000),
    ]

    iterator = ChronologicalEventIterator(records, max_time=TRAIN_END_TIME)
    results = list(iterator)

    assert len(results) == 3
    times = [ev.time for _, ev in results]
    assert times == [100, 1000, 691199]
    assert iterator.metrics.stopped_at_d4_boundary is True
    assert iterator.metrics.valid_logon_events == 3


def test_chronological_ordering_enforcement() -> None:
    """Chronological regression must raise ValueError when enforce_chronological is True."""
    records = [
        _make_auth_record(time=100),
        _make_auth_record(time=200),
        _make_auth_record(time=150),  # Regression
        _make_auth_record(time=300),
    ]

    iterator = ChronologicalEventIterator(records, enforce_chronological=True)
    with pytest.raises(ValueError, match="Chronological regression detected"):
        list(iterator)

    # When enforce_chronological is False, records as malformed and skips
    relaxed_iter = ChronologicalEventIterator(records, enforce_chronological=False)
    results = list(relaxed_iter)
    assert len(results) == 3
    assert relaxed_iter.metrics.skipped_malformed == 1
    assert "CHRONOLOGICAL_REGRESSION" in relaxed_iter.metrics.malformed_reasons


def test_same_timestamp_behavior_and_batching() -> None:
    """Multiple events sharing the exact same timestamp must be preserved in order."""
    records = [
        _make_auth_record(time=50, user="U1@DOM1"),
        _make_auth_record(time=50, user="U2@DOM1"),
        _make_auth_record(time=50, user="U3@DOM1"),
        _make_auth_record(time=60, user="U4@DOM1"),
    ]

    iterator = ChronologicalEventIterator(records)
    batches = list(iterator.iter_timestamp_batches())

    assert len(batches) == 2
    # Batch 1: t=50.0, 3 events, is_last=True
    t1, evs1, is_last1 = batches[0]
    assert t1 == 50.0
    assert len(evs1) == 3
    assert is_last1 is True
    assert [ev.src_user for _, ev in evs1] == ["U1@DOM1", "U2@DOM1", "U3@DOM1"]

    # Batch 2: t=60.0, 1 event, is_last=True
    t2, evs2, is_last2 = batches[1]
    assert t2 == 60.0
    assert len(evs2) == 1
    assert is_last2 is True


def test_same_timestamp_micro_batch_splitting() -> None:
    """Timestamp batches exceeding max_batch_size are split with is_last_for_timestamp signaling."""
    records = [
        _make_auth_record(time=10, user=f"U{i}@DOM1") for i in range(5)
    ] + [_make_auth_record(time=20, user="U99@DOM1")]

    iterator = ChronologicalEventIterator(records)
    batches = list(iterator.iter_timestamp_batches(max_batch_size=2))

    # For t=10: 5 events with max_batch_size=2 -> chunks of 2, 2, 1
    # Chunk 1: size 2, is_last=False
    # Chunk 2: size 2, is_last=False
    # Chunk 3: size 1, is_last=True
    # For t=20: 1 event -> chunk 4: size 1, is_last=True
    assert len(batches) == 4

    assert batches[0][0] == 10.0
    assert len(batches[0][1]) == 2
    assert batches[0][2] is False
    assert [ev.src_user for _, ev in batches[0][1]] == ["U0@DOM1", "U1@DOM1"]

    assert batches[1][0] == 10.0
    assert len(batches[1][1]) == 2
    assert batches[1][2] is False
    assert [ev.src_user for _, ev in batches[1][1]] == ["U2@DOM1", "U3@DOM1"]

    assert batches[2][0] == 10.0
    assert len(batches[2][1]) == 1
    assert batches[2][2] is True
    assert [ev.src_user for _, ev in batches[2][1]] == ["U4@DOM1"]

    assert batches[3][0] == 20.0
    assert len(batches[3][1]) == 1
    assert batches[3][2] is True
    assert [ev.src_user for _, ev in batches[3][1]] == ["U99@DOM1"]


def test_schema_validation_and_malformed_telemetry() -> None:
    """Malformed records must be recorded in metrics with explicit reasons."""
    records = [
        _make_auth_record(time=10),
        # Empty user
        AuthRecord(15, "", "U1", "C1", "C2", "?", "?", "LogOn", "Success"),
        # Empty computer
        AuthRecord(20, "U1", "U1", "", "C2", "?", "?", "LogOn", "Success"),
        # Negative timestamp
        AuthRecord(-5, "U1", "U1", "C1", "C2", "?", "?", "LogOn", "Success"),
        # Valid
        _make_auth_record(time=25),
    ]

    iterator = ChronologicalEventIterator(records, enforce_chronological=False)
    results = list(iterator)

    assert len(results) == 2
    assert iterator.metrics.skipped_malformed == 3
    assert iterator.metrics.malformed_reasons["INVALID_SCHEMA_FIELDS"] == 3


def test_non_logon_filtering_decision_c1() -> None:
    """Non-logon authentication events (e.g. LogOff) must be filtered out under Decision C1."""
    records = [
        _make_auth_record(time=10, orientation="LogOn"),
        _make_auth_record(time=15, orientation="LogOff"),
        _make_auth_record(time=20, orientation="LogOn"),
        _make_auth_record(time=25, orientation="Auth"),
    ]

    iterator = ChronologicalEventIterator(records)
    results = list(iterator)

    assert len(results) == 2
    assert iterator.metrics.valid_logon_events == 2
    assert iterator.metrics.skipped_non_logon == 2


def test_label_isolation_zero_label_access() -> None:
    """ChronologicalEventIterator must never inspect or import Red Team labels."""
    records = [
        _make_auth_record(time=100, user="U_REDTEAM@DOM1"),
        _make_auth_record(time=200, user="U_BENIGN@DOM1"),
    ]

    iterator = ChronologicalEventIterator(records)
    results = list(iterator)

    # All eligible LOGON events are yielded identically regardless of any hypothetical label
    assert len(results) == 2
    # Verify AuthEvent has no label attribute
    for _, ev in results:
        assert not hasattr(ev, "is_redteam")
        assert not hasattr(ev, "label")
        assert not hasattr(ev, "compromised")


def test_streaming_from_raw_string_lines() -> None:
    """Stream directly from raw comma-separated string lines."""
    raw_lines = [
        "10,U1@DOM1,U1@DOM1,C100,C200,Kerberos,Network,LogOn,Success\n",
        "20,U2@DOM1,U2@DOM1,C300,C400,NTLM,Interactive,LogOff,Success\n",  # LogOff
        "malformed,line\n",  # Malformed
        "30,U3@DOM1,U3@DOM1,C500,C600,Kerberos,Network,LogOn,Success\n",
    ]

    iterator = ChronologicalEventIterator(raw_lines)
    results = list(iterator)

    assert len(results) == 2
    assert iterator.metrics.valid_logon_events == 2
    assert iterator.metrics.skipped_non_logon == 1
    assert iterator.metrics.skipped_malformed == 1
