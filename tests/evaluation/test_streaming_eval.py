"""Equivalence tests between StreamingPartitionEvaluator and evaluate_partition_scores."""

from __future__ import annotations

import random

import pytest

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.evaluation.budget_eval import (
    ALERT_BUDGETS_PER_DAY,
    evaluate_partition_scores,
)
from graphsentinel.evaluation.streaming_eval import StreamingPartitionEvaluator
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent


def _make_scored(
    time: int,
    user: str,
    src: str,
    dst: str,
    score: float,
    model: str = "TestModel",
    event_id: str | None = None,
) -> ScoredEvent:
    auth = AuthEvent(
        time=time,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
    )
    return ScoredEvent.from_event(auth, model_name=model, score=score, event_id=event_id)


def _run_both_evaluators(
    events: list[ScoredEvent],
    ground_truth_keys: set[tuple[int, str, str, str]],
    split: SplitPartition,
    budgets_per_day: tuple[int, ...] = ALERT_BUDGETS_PER_DAY,
    authoritative_partition_positives: int | None = None,
    is_partial_evaluation: bool = False,
    spill_chunk_size: int = 17,
    max_direct_positives: int = 50_000,
) -> tuple[dict, dict, dict]:
    ref_report = evaluate_partition_scores(
        scored_events=events,
        ground_truth_keys=ground_truth_keys,
        split=split,
        budgets_per_day=budgets_per_day,
        authoritative_partition_positives=authoritative_partition_positives,
        is_partial_evaluation=is_partial_evaluation,
    )
    with StreamingPartitionEvaluator(
        split=split,
        model_name=events[0].model_name,
        ground_truth_keys=ground_truth_keys,
        budgets_per_day=budgets_per_day,
        authoritative_partition_positives=authoritative_partition_positives,
        is_partial_evaluation=is_partial_evaluation,
        spill_chunk_size=spill_chunk_size,
        max_direct_positives=max_direct_positives,
    ) as stream_eval:
        stream_eval.add_events(events)
        stream_report = stream_eval.finalize()
        daily = stream_eval.get_daily_breakdown()

    return ref_report.to_dict(), stream_report.to_dict(), daily


def test_multiday_all_four_budgets_and_test_denominator_307() -> None:
    """Streaming evaluator matches reference across Days 12-14, K={50,100,500,1000}, denom=307."""
    rng = random.Random(42)
    day_starts = [1036800, 1123200, 1209600]  # Days 12, 13, 14
    events: list[ScoredEvent] = []
    gt_keys: set[tuple[int, str, str, str]] = set()

    for day_idx_offset, d_start in enumerate(day_starts):
        for i in range(1200):
            t = d_start + (i // 3) * 10
            u = f"U_{day_idx_offset}_{i:04d}"
            s = f"C_S_{i % 7}"
            d = f"C_D_{i % 13}"
            # Include ties and varying scores
            if i in (20, 75, 450, 950):
                score = 1.0 - (i / 2000.0)
                gt_keys.add((t, u, s, d))
            elif i < 150:
                score = 1.0  # heavy score tie tier
            else:
                score = round(rng.uniform(0.0, 0.9), 3)
            events.append(_make_scored(t, u, s, d, score, model="FirstSeenEdge"))

    rng.shuffle(events)
    ref_d, stream_d, daily = _run_both_evaluators(
        events=events,
        ground_truth_keys=gt_keys,
        split=SplitPartition.TEST,
        budgets_per_day=ALERT_BUDGETS_PER_DAY,
        spill_chunk_size=250,
    )
    assert stream_d == ref_d
    assert stream_d["total_partition_positives"] == 307
    assert stream_d["candidates_positive_count"] == 12
    assert stream_d["is_partial_evaluation"] is True
    assert set(daily.keys()) == {12, 13, 14}
    for d_num in (12, 13, 14):
        assert daily[d_num]["candidate_rows"] == 1200
        assert daily[d_num]["positives_in_day"] == 4


def test_exact_k_boundary_ties_and_identical_6tuple_ties() -> None:
    """K-boundary ties and all-6-field identical events match Python stable sort exactly."""
    day8 = 691200
    events = [
        # Identical timestamp & score, distinguished by user/src/dst/event_id
        _make_scored(day8 + 10, "U_B", "C1", "D1", 1.0, event_id="e2"),
        _make_scored(day8 + 10, "U_A", "C1", "D1", 1.0, event_id="e1"),
        _make_scored(day8 + 10, "U_A", "C1", "D1", 1.0, event_id="e0"),
        # Two events identical across all 6 sort_key fields (must follow arrival order)
        _make_scored(day8 + 10, "U_TIE", "C1", "D1", 0.5, event_id="same"),
        _make_scored(day8 + 10, "U_TIE", "C1", "D1", 0.5, event_id="same"),
        _make_scored(day8 + 10, "U_LOW", "C2", "D2", 0.5, event_id="e3"),
    ]
    gt_keys = {(day8 + 10, "U_A", "C1", "D1"), (day8 + 10, "U_TIE", "C1", "D1")}

    ref_d, stream_d, _ = _run_both_evaluators(
        events=events,
        ground_truth_keys=gt_keys,
        split=SplitPartition.VAL,
        budgets_per_day=(1, 2, 3, 4, 5),
        authoritative_partition_positives=2,
        spill_chunk_size=2,
    )
    assert stream_d == ref_d


def test_duplicate_rows_and_duplicate_positive_displacement() -> None:
    """Duplicate rows consume budget slots, cap positive key hits at 1, and match rank dist."""
    day8 = 691200
    events = [
        # Duplicate positive row at score 1.0 consuming 2 slots at K=2
        _make_scored(day8 + 10, "U_P1", "C1", "D1", 1.0),
        _make_scored(day8 + 10, "U_P1", "C1", "D1", 1.0),
        # Second positive displaced to rank 3
        _make_scored(day8 + 20, "U_P2", "C1", "D2", 0.8),
        # Background rows
        _make_scored(day8 + 30, "U_BG1", "C1", "D3", 0.6),
        _make_scored(day8 + 40, "U_BG2", "C1", "D4", 0.4),
    ]
    gt_keys = {(day8 + 10, "U_P1", "C1", "D1"), (day8 + 20, "U_P2", "C1", "D2")}

    ref_d, stream_d, _ = _run_both_evaluators(
        events=events,
        ground_truth_keys=gt_keys,
        split=SplitPartition.VAL,
        budgets_per_day=(1, 2, 3),
        authoritative_partition_positives=2,
        spill_chunk_size=2,
    )
    assert stream_d == ref_d
    # At K=2, duplicate P1 consumed both slots so P2 is excluded -> recall = 0.5
    assert stream_d["budget_results"][2]["matched_positives_detected"] == 1
    assert stream_d["budget_results"][2]["recall_at_k"] == 0.5
    assert stream_d["budget_results"][3]["matched_positives_detected"] == 2
    assert stream_d["rank_distribution"]["positives_ranked"] == 3


def test_external_merge_fallback_and_zero_positive_and_empty_error() -> None:
    """External merge-sort fallback (P > max_direct_positives) and edge cases match reference."""
    day12 = 1036800
    events: list[ScoredEvent] = []
    gt_keys: set[tuple[int, str, str, str]] = set()
    for i in range(60):
        t = day12 + (i // 3) * 15
        u = f"U_{i:03d}"
        score = float(60 - i) / 60.0 if i % 2 == 0 else 0.5
        events.append(_make_scored(t, u, "C1", f"D_{i % 5}", score))
        if i % 3 == 0:
            gt_keys.add((t, u, "C1", f"D_{i % 5}"))

    # Force external merge-sort path via small max_direct_positives=5 and small spill_chunk_size=7
    ref_d, stream_d, _ = _run_both_evaluators(
        events=events,
        ground_truth_keys=gt_keys,
        split=SplitPartition.TEST,
        budgets_per_day=(5, 10, 50),
        authoritative_partition_positives=307,
        spill_chunk_size=7,
        max_direct_positives=5,
    )
    assert stream_d == ref_d

    # Zero positive matches path
    ref_zero, stream_zero, _ = _run_both_evaluators(
        events=events,
        ground_truth_keys=set(),
        split=SplitPartition.TEST,
        budgets_per_day=(5, 10),
        authoritative_partition_positives=307,
        spill_chunk_size=10,
    )
    assert stream_zero == ref_zero
    assert stream_zero["rank_distribution"]["positives_ranked"] == 0

    # Empty input raises ValueError identically
    with StreamingPartitionEvaluator(
        split=SplitPartition.VAL,
        model_name="TestModel",
        ground_truth_keys=set(),
    ) as empty_eval:
        with pytest.raises(ValueError, match="empty"):
            empty_eval.finalize()

    # Non-finite score rejected immediately
    with StreamingPartitionEvaluator(
        split=SplitPartition.VAL,
        model_name="TestModel",
        ground_truth_keys=set(),
    ) as bad_eval:
        with pytest.raises(ValueError, match="Non-finite"):
            bad_eval.add_scored_record(day12, "U1", "C1", "D1", float("nan"))
