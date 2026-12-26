"""Tests for alert-budget evaluation and positive rank distribution metrics."""

from __future__ import annotations

import random

import pytest

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.evaluation.budget_eval import (
    evaluate_partition_scores,
    scored_event_sort_key,
)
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


class TestBudgetEvaluation:
    """Test suite for chronological alert budget evaluation."""

    def test_recall_at_k_and_unmatched_alerts(self) -> None:
        """Recall@K must reflect known positives captured in top-K alerts per day."""
        # Create day 8 events (validation period: 691200 to 777600)
        day8_start = 691200
        events: list[ScoredEvent] = []

        # 2 known positives with high scores
        pos1 = (day8_start + 100, "U_ATTACK", "C_SRC", "C_TARGET1")
        pos2 = (day8_start + 200, "U_ATTACK", "C_SRC", "C_TARGET2")
        ground_truth = {pos1, pos2}

        events.append(_make_scored(pos1[0], pos1[1], pos1[2], pos1[3], score=10.0))
        events.append(_make_scored(pos2[0], pos2[1], pos2[2], pos2[3], score=9.0))

        # Add 98 background events with lower scores (0.0 to 1.0)
        for i in range(98):
            events.append(
                _make_scored(
                    time=day8_start + 300 + i,
                    user=f"U_BENIGN_{i}",
                    src="C1",
                    dst=f"C_DST_{i}",
                    score=float(i) / 100.0,
                )
            )

        # Total 100 events on Day 8, synthetic test universe has 2 positives
        report = evaluate_partition_scores(
            scored_events=events,
            ground_truth_keys=ground_truth,
            split=SplitPartition.VAL,
            budgets_per_day=(1, 2, 50, 100),
            authoritative_partition_positives=2,
        )

        assert report.split == SplitPartition.VAL
        assert report.total_candidate_events == 100
        assert report.total_partition_positives == 2
        assert report.candidates_positive_count == 2
        assert not report.is_partial_evaluation
        assert report.num_days == 1

        # Budget K=1: only pos1 captured -> recall 1/2 = 0.5
        b1 = report.budget_results[1]
        assert b1.matched_positives_detected == 1
        assert b1.recall_at_k == 0.5
        assert b1.candidate_recall_at_k == 0.5
        assert b1.unmatched_alerts_count == 0  # 1 alert, 1 matched

        # Budget K=2: both pos1 and pos2 captured -> recall 2/2 = 1.0
        b2 = report.budget_results[2]
        assert b2.matched_positives_detected == 2
        assert b2.recall_at_k == 1.0
        assert b2.candidate_recall_at_k == 1.0
        assert b2.unmatched_alerts_count == 0  # 2 alerts, 2 matched

        # Budget K=50: both captured -> recall 1.0, 48 unmatched alerts
        b50 = report.budget_results[50]
        assert b50.matched_positives_detected == 2
        assert b50.recall_at_k == 1.0
        assert b50.candidate_recall_at_k == 1.0
        assert b50.unmatched_alerts_count == 48

        # Rank distribution: ranks should be 1 and 2
        rank_dist = report.rank_distribution
        assert rank_dist.total_positives == 2
        assert rank_dist.positives_ranked == 2
        assert rank_dist.mean_rank == 1.5
        assert rank_dist.median_rank == 1.5
        assert rank_dist.mrr == pytest.approx((1.0 / 1.0 + 1.0 / 2.0) / 2.0)

    def test_partial_evaluation_preserves_authoritative_denominator(self) -> None:
        """Truncated evaluation must preserve D4 full-partition denominator (e.g. 266 for VAL)."""
        day8_start = 691200
        events: list[ScoredEvent] = []

        # 2 known positives present in truncated candidate stream
        pos1 = (day8_start + 100, "U_ATTACK", "C_SRC", "C_TARGET1")
        pos2 = (day8_start + 200, "U_ATTACK", "C_SRC", "C_TARGET2")
        ground_truth = {pos1, pos2}

        events.append(_make_scored(pos1[0], pos1[1], pos1[2], pos1[3], score=10.0))
        events.append(_make_scored(pos2[0], pos2[1], pos2[2], pos2[3], score=9.0))
        for i in range(10):
            events.append(
                _make_scored(
                    time=day8_start + 300 + i,
                    user=f"U_BENIGN_{i}",
                    src="C1",
                    dst=f"C_DST_{i}",
                    score=0.1,
                )
            )

        # Evaluate without providing authoritative denominator -> defaults to D4 VAL (266)
        report = evaluate_partition_scores(
            scored_events=events,
            ground_truth_keys=ground_truth,
            split=SplitPartition.VAL,
            budgets_per_day=(1, 2),
            is_partial_evaluation=True,
        )

        assert report.is_partial_evaluation is True
        assert report.total_partition_positives == 266
        assert report.candidates_positive_count == 2

        # At K=2, both 2 detected candidates are captured:
        # candidate_recall_at_k is 2 / 2 = 1.0
        # recall_at_k against authoritative full partition is 2 / 266
        b2 = report.budget_results[2]
        assert b2.matched_positives_detected == 2
        assert b2.candidate_recall_at_k == 1.0
        assert b2.recall_at_k == pytest.approx(2.0 / 266.0)
        assert b2.is_partial_evaluation is True

        b1 = report.budget_results[1]
        assert b1.matched_positives_detected == 1
        assert b1.candidate_recall_at_k == 0.5
        assert b1.recall_at_k == pytest.approx(1.0 / 266.0)

    def test_deterministic_tie_breaking_order(self) -> None:
        """Verify secondary tie-breaking ordering: time -> src_user -> src -> dst -> event_id."""
        day8_start = 691200
        # All events have identical anomaly score = 1.0
        e_base = _make_scored(day8_start + 10, "U1", "C1", "D1", 1.0, event_id="eid_a")
        e_later_time = _make_scored(day8_start + 20, "U1", "C1", "D1", 1.0, event_id="eid_a")
        e_lex_user = _make_scored(day8_start + 10, "U2", "C1", "D1", 1.0, event_id="eid_a")
        e_lex_src = _make_scored(day8_start + 10, "U1", "C2", "D1", 1.0, event_id="eid_a")
        e_lex_dst = _make_scored(day8_start + 10, "U1", "C1", "D2", 1.0, event_id="eid_a")
        e_lex_eid = _make_scored(day8_start + 10, "U1", "C1", "D1", 1.0, event_id="eid_b")

        # Key comparisons
        assert scored_event_sort_key(e_base) < scored_event_sort_key(e_later_time)
        assert scored_event_sort_key(e_base) < scored_event_sort_key(e_lex_user)
        assert scored_event_sort_key(e_base) < scored_event_sort_key(e_lex_src)
        assert scored_event_sort_key(e_base) < scored_event_sort_key(e_lex_dst)
        assert scored_event_sort_key(e_base) < scored_event_sort_key(e_lex_eid)

        events = [e_later_time, e_lex_eid, e_lex_dst, e_lex_src, e_lex_user, e_base]
        sorted_evs = sorted(events, key=scored_event_sort_key)
        assert sorted_evs[0] == e_base
        assert sorted_evs[1] == e_lex_eid
        assert sorted_evs[2] == e_lex_dst
        assert sorted_evs[3] == e_lex_src
        assert sorted_evs[4] == e_lex_user
        assert sorted_evs[5] == e_later_time

    def test_first_seen_edge_many_tied_candidates(self) -> None:
        """Simulate First-Seen-Edge where 100 candidates share score 1.0 on a single day."""
        day12_start = 1036800  # Day 12
        events: list[ScoredEvent] = []
        positives: set[tuple[int, str, str, str]] = set()

        # 100 candidate events all with score 1.0
        for i in range(100):
            # i=5, 15, 25 are ground truth positives
            u = f"U{i:03d}"
            ev = _make_scored(
                time=day12_start + i * 10,
                user=u,
                src="C_SRC",
                dst=f"C_DST_{i:03d}",
                score=1.0,
                model="FirstSeenEdge",
            )
            events.append(ev)
            if i in (5, 15, 25):
                positives.add(ev.primary_key)

        # Evaluate with budget K=50
        report = evaluate_partition_scores(
            scored_events=events,
            ground_truth_keys=positives,
            split=SplitPartition.TEST,
            budgets_per_day=(50,),
            authoritative_partition_positives=307,
            is_partial_evaluation=True,
        )

        b50 = report.budget_results[50]
        # Top 50 are events 0 to 49 (time ascending). All 3 positives (5, 15, 25) are in top 50.
        assert b50.total_budget_alerts == 50
        assert b50.matched_positives_detected == 3
        assert b50.unmatched_alerts_count == 47

        # Shuffle input and verify exact identical selection
        shuffled = list(events)
        random.Random(42).shuffle(shuffled)
        report_shuffled = evaluate_partition_scores(
            scored_events=shuffled,
            ground_truth_keys=positives,
            split=SplitPartition.TEST,
            budgets_per_day=(50,),
            authoritative_partition_positives=307,
            is_partial_evaluation=True,
        )
        b50_shuffled = report_shuffled.budget_results[50]
        assert b50_shuffled.total_budget_alerts == b50.total_budget_alerts
        assert b50_shuffled.matched_positives_detected == b50.matched_positives_detected
        assert b50_shuffled.unmatched_alerts_count == b50.unmatched_alerts_count
        assert b50_shuffled.recall_at_k == b50.recall_at_k

    def test_input_order_permutation_invariance(self) -> None:
        """Shuffling input candidate list must produce 100% identical evaluation metrics."""
        day8_start = 691200
        events: list[ScoredEvent] = []
        positives: set[tuple[int, str, str, str]] = set()

        # 120 events with three score tiers (1.0, 0.5, 0.0), 40 in each tier
        for i in range(120):
            score_tier = 1.0 if i < 40 else (0.5 if i < 80 else 0.0)
            u = f"U{i:03d}"
            ev = _make_scored(
                time=day8_start + (i % 40) * 10,
                user=u,
                src=f"C_SRC_{i % 5}",
                dst=f"C_DST_{i % 10}",
                score=score_tier,
                model="TestGNN",
            )
            events.append(ev)
            if i in (2, 10, 45, 55, 90):
                positives.add(ev.primary_key)

        base_report = evaluate_partition_scores(
            scored_events=events,
            ground_truth_keys=positives,
            split=SplitPartition.VAL,
            budgets_per_day=(1, 5, 20, 50, 100),
            authoritative_partition_positives=266,
            is_partial_evaluation=True,
        )
        base_dict = base_report.to_dict()

        # Test across 10 random permutations
        for seed in range(10):
            permuted = list(events)
            random.Random(seed).shuffle(permuted)

            shuffled_report = evaluate_partition_scores(
                scored_events=permuted,
                ground_truth_keys=positives,
                split=SplitPartition.VAL,
                budgets_per_day=(1, 5, 20, 50, 100),
                authoritative_partition_positives=266,
                is_partial_evaluation=True,
            )
            shuffled_dict = shuffled_report.to_dict()

            assert shuffled_dict == base_dict, f"Mismatch on shuffle seed {seed}"

    def test_repeated_evaluation_determinism(self) -> None:
        """Repeated evaluations of the exact same event stream yield identical results."""
        day8_start = 691200
        events = [
            _make_scored(day8_start + 10, "U1", "C1", "D1", 1.0),
            _make_scored(day8_start + 20, "U2", "C1", "D2", 1.0),
            _make_scored(day8_start + 30, "U3", "C1", "D3", 0.5),
        ]
        gt = {events[0].primary_key}

        first_rep = evaluate_partition_scores(
            scored_events=events,
            ground_truth_keys=gt,
            split=SplitPartition.VAL,
            budgets_per_day=(1, 2),
            authoritative_partition_positives=266,
            is_partial_evaluation=True,
        ).to_dict()

        for _ in range(5):
            rep = evaluate_partition_scores(
                scored_events=events,
                ground_truth_keys=gt,
                split=SplitPartition.VAL,
                budgets_per_day=(1, 2),
                authoritative_partition_positives=266,
                is_partial_evaluation=True,
            ).to_dict()
            assert rep == first_rep

    def test_exact_duplicate_candidate_rows_handling(self) -> None:
        """Exact duplicate rows with identical canonical fields count as 1 unique positive hit."""
        day8_start = 691200
        # Two rows with identical time, user, src, dst, and score
        ev1 = _make_scored(day8_start + 10, "U1", "C1", "D1", 1.0, event_id="row_1")
        ev2 = _make_scored(day8_start + 10, "U1", "C1", "D1", 1.0, event_id="row_2")
        ev3 = _make_scored(day8_start + 20, "U2", "C1", "D2", 0.5, event_id="row_3")

        gt = {ev1.primary_key}  # (day8_start + 10, "U1", "C1", "D1")

        report = evaluate_partition_scores(
            scored_events=[ev1, ev2, ev3],
            ground_truth_keys=gt,
            split=SplitPartition.VAL,
            budgets_per_day=(1, 2),
            authoritative_partition_positives=266,
            is_partial_evaluation=True,
        )

        # At K=1: only ev1 (row_1) is selected because "row_1" < "row_2"
        b1 = report.budget_results[1]
        assert b1.matched_positives_detected == 1
        assert b1.unmatched_alerts_count == 0

        # At K=2: both ev1 and ev2 are selected. Both share ev1.primary_key.
        # Unique hits set contains only 1 key -> matched_positives_detected is 1!
        b2 = report.budget_results[2]
        assert b2.total_budget_alerts == 2
        assert b2.matched_positives_detected == 1
        assert b2.unmatched_alerts_count == 1  # 2 alerts - 1 matched positive key

