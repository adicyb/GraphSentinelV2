"""Chronological utilities and partition boundary handling for GraphSentinel.

Preserves dataset-relative timestamps in integer seconds and enforces
the frozen Decision D4 split boundaries over the multimodal evaluation window.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphsentinel.schema.enums import SplitPartition

# Dataset collection constants
SECONDS_PER_DAY = 86400

# Frozen Decision D4 boundaries in dataset-relative seconds:
# Half-open intervals: [start, end)
TRAIN_START_TIME = 0  # Day 0.0 start
TRAIN_END_TIME = 691200  # Day 8.0 start (end of Day 7)
VAL_START_TIME = 691200  # Day 8.0 start
VAL_END_TIME = 1036800  # Day 12.0 start (end of Day 11)
TEST_START_TIME = 1036800  # Day 12.0 start
TEST_END_TIME = 1296000  # Day 15.0 start (end of Day 14, multimodal window end)
MULTIMODAL_WINDOW_END = 1296000


@dataclass(frozen=True, slots=True)
class D4SplitBoundaries:
    """Frozen Decision D4 chronological boundary timestamps in seconds."""

    train_start_time: int = TRAIN_START_TIME
    train_end_time: int = TRAIN_END_TIME
    val_start_time: int = VAL_START_TIME
    val_end_time: int = VAL_END_TIME
    test_start_time: int = TEST_START_TIME
    test_end_time: int = TEST_END_TIME
    multimodal_window_end: int = MULTIMODAL_WINDOW_END


D4_SPLIT_BOUNDARIES = D4SplitBoundaries()


def time_to_day(time_sec: int) -> int:
    """Calculate 0-based day index from dataset-relative seconds.

    Day index = floor(time_sec / 86400).
    """
    if time_sec < 0:
        raise ValueError(f"Dataset-relative time cannot be negative: {time_sec}")
    return time_sec // SECONDS_PER_DAY


def get_split_partition(time_sec: int) -> SplitPartition:
    """Determine the chronological split partition under Decision D4.

    Args:
        time_sec: Dataset-relative timestamp in seconds.

    Returns:
        SplitPartition enum: TRAIN, VAL, TEST, or OUT_OF_WINDOW.
    """
    from graphsentinel.schema.enums import SplitPartition

    if time_sec < 0:
        raise ValueError(f"Dataset-relative time cannot be negative: {time_sec}")

    if time_sec < TRAIN_END_TIME:
        return SplitPartition.TRAIN
    elif time_sec < VAL_END_TIME:
        return SplitPartition.VAL
    elif time_sec < TEST_END_TIME:
        return SplitPartition.TEST
    else:
        return SplitPartition.OUT_OF_WINDOW


def is_in_multimodal_window(time_sec: int) -> bool:
    """Check if a timestamp falls within the 15-day multimodal window (Days 0–14)."""
    return 0 <= time_sec < MULTIMODAL_WINDOW_END


def validate_chronological_order(timestamps: Iterable[int]) -> bool:
    """Verify that a sequence of timestamps is monotonically non-decreasing.

    Returns:
        True if monotonically ordered, False otherwise.
    """
    prev_time = -1
    for t in timestamps:
        if t < prev_time:
            return False
        prev_time = t
    return True


def assert_chronological_order(timestamps: Iterable[int]) -> None:
    """Assert that timestamps are monotonically non-decreasing.

    Raises:
        ValueError: If any timestamp moves backward in time.
    """
    prev_time = -1
    for idx, t in enumerate(timestamps):
        if t < prev_time:
            raise ValueError(
                f"Chronological violation at index {idx}: timestamp {t} < previous {prev_time}"
            )
        prev_time = t


class ChronologicalStreamValidator:
    """Stateful stream validator asserting non-decreasing timestamps.

    Maintains the previous timestamp observed in an event stream and raises
    ValueError immediately if a chronological monotonicity violation occurs.
    """

    __slots__ = ("events_checked", "prev_time")

    def __init__(self) -> None:
        self.prev_time: int = -1
        self.events_checked: int = 0

    def check(self, current_time: int, context: str = "") -> None:
        """Assert current_time >= prev_time.

        Raises:
            ValueError: If current_time < prev_time.
        """
        if current_time < self.prev_time:
            ctx_msg = f" in {context}" if context else ""
            raise ValueError(
                f"Chronological stream violation{ctx_msg} at event {self.events_checked}: "
                f"timestamp {current_time} < previous timestamp {self.prev_time}"
            )
        self.prev_time = current_time
        self.events_checked += 1
