"""Targeted unit tests for chronological utilities, timestamp boundaries, and event ordering."""

from __future__ import annotations

import pytest

from graphsentinel.schema.enums import Modality, SplitPartition
from graphsentinel.schema.events import AuthEvent, SecurityEvent
from graphsentinel.utils.chronological import (
    MULTIMODAL_WINDOW_END,
    TEST_END_TIME,
    TEST_START_TIME,
    TRAIN_END_TIME,
    TRAIN_START_TIME,
    VAL_END_TIME,
    VAL_START_TIME,
    ChronologicalStreamValidator,
    assert_chronological_order,
    get_split_partition,
    is_in_multimodal_window,
    time_to_day,
    validate_chronological_order,
)


class TestChronologicalPartitionBoundaries:
    """Verifies that Decision D4 boundaries are strictly preserved."""

    def test_frozen_numerical_boundaries(self) -> None:
        assert TRAIN_START_TIME == 0
        assert TRAIN_END_TIME == 691200
        assert VAL_START_TIME == 691200
        assert VAL_END_TIME == 1036800
        assert TEST_START_TIME == 1036800
        assert TEST_END_TIME == 1296000
        assert MULTIMODAL_WINDOW_END == 1296000

    def test_partition_assignment_d4(self) -> None:
        # Train: [0, 691200) -> Days 0-7
        assert get_split_partition(0) == SplitPartition.TRAIN
        assert get_split_partition(100) == SplitPartition.TRAIN
        assert get_split_partition(691199) == SplitPartition.TRAIN

        # Validation: [691200, 1036800) -> Days 8-11
        assert get_split_partition(691200) == SplitPartition.VAL
        assert get_split_partition(800000) == SplitPartition.VAL
        assert get_split_partition(1036799) == SplitPartition.VAL

        # Test: [1036800, 1296000) -> Days 12-14
        assert get_split_partition(1036800) == SplitPartition.TEST
        assert get_split_partition(1100000) == SplitPartition.TEST
        assert get_split_partition(1295999) == SplitPartition.TEST

        # Out of multimodal window: >= 1296000 -> Days 15+
        assert get_split_partition(1296000) == SplitPartition.OUT_OF_WINDOW
        assert get_split_partition(2000000) == SplitPartition.OUT_OF_WINDOW

    def test_day_index_calculation(self) -> None:
        assert time_to_day(0) == 0
        assert time_to_day(86399) == 0
        assert time_to_day(86400) == 1
        assert time_to_day(691199) == 7  # Last second of Day 7
        assert time_to_day(691200) == 8  # Start of Day 8 (Validation start)
        assert time_to_day(1036800) == 12  # Start of Day 12 (Test start)
        assert time_to_day(1295999) == 14  # Last second of Day 14 (Window end)
        assert time_to_day(1296000) == 15  # Day 15 (Out of multimodal window)

    def test_multimodal_window_check(self) -> None:
        assert is_in_multimodal_window(0) is True
        assert is_in_multimodal_window(691200) is True
        assert is_in_multimodal_window(1295999) is True
        assert is_in_multimodal_window(1296000) is False
        assert is_in_multimodal_window(5000000) is False

    def test_negative_timestamp_raises_error(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            time_to_day(-1)
        with pytest.raises(ValueError, match="negative"):
            get_split_partition(-100)


class TestEventChronologicalOrdering:
    """Verifies that SecurityEvent sorting maintains strict temporal monotonicity."""

    def _make_event(self, time_sec: int, eid: str) -> SecurityEvent:
        auth = AuthEvent(
            time=time_sec,
            src_user="U1",
            dst_user="U1",
            src_computer="C1",
            dst_computer="C2",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
        )
        return SecurityEvent(
            event_id=eid,
            time=time_sec,
            primary_modality=Modality.AUTH,
            auth=auth,
        )

    def test_security_event_sorting(self) -> None:
        e1 = self._make_event(10, "event_10")
        e2 = self._make_event(50, "event_50")
        e3 = self._make_event(100, "event_100")

        events = [e3, e1, e2]
        sorted_events = sorted(events)
        assert sorted_events == [e1, e2, e3]

    def test_security_event_deterministic_tie_breaking(self) -> None:
        e1 = self._make_event(100, "event_a")
        e2 = self._make_event(100, "event_b")

        assert e1 < e2
        assert sorted([e2, e1]) == [e1, e2]

    def test_chronological_validator(self) -> None:
        assert validate_chronological_order([1, 5, 10, 10, 20]) is True
        assert validate_chronological_order([1, 10, 5, 20]) is False

        assert_chronological_order([0, 100, 200, 200, 500])
        with pytest.raises(ValueError, match="Chronological violation"):
            assert_chronological_order([100, 50, 200])

    def test_chronological_stream_validator(self) -> None:
        validator = ChronologicalStreamValidator()
        validator.check(10, context="test")
        validator.check(20, context="test")
        validator.check(20, context="test")  # Equal timestamps allowed
        validator.check(35, context="test")
        assert validator.events_checked == 4
        assert validator.prev_time == 35

        with pytest.raises(ValueError, match="Chronological stream violation in test"):
            validator.check(30, context="test")


def test_utils_and_schema_import_order_independent() -> None:
    """Fresh Python processes must succeed whether utils or schema is imported first."""
    import subprocess
    import sys

    snippets = (
        "import graphsentinel.utils; import graphsentinel.utils.chronological; "
        "import graphsentinel.schema; from graphsentinel.schema.enums import SplitPartition; "
        "assert graphsentinel.utils.get_split_partition(0) == SplitPartition.TRAIN",
        "import graphsentinel.utils.chronological as c; "
        "from graphsentinel.schema.enums import SplitPartition; "
        "assert c.get_split_partition(691200) == SplitPartition.VAL",
        "import graphsentinel.schema; import graphsentinel.utils; "
        "from graphsentinel.schema.enums import SplitPartition; "
        "assert graphsentinel.utils.get_split_partition(1036800) == SplitPartition.TEST",
    )
    for snippet in snippets:
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"

