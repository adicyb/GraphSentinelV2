"""Chronological alert-budget evaluation and ranking metrics without negative labels.

METHODOLOGICAL ADHERENCE:
1. Decision D4: Evaluated over Train [0, 691200)s, Val [691200, 1036800)s, Test [1036800, 1296000)s.
2. Section 7.1: Zero confirmed negative ground truth. Unlabeled telemetry is UNKNOWN, not benign.
   Conventional PR-AUC, precision, and true FPR are strictly prohibited.
3. Predefined alert budgets: K in {50, 100, 500, 1000} alerts/day.
4. Alerts exceeding budget that do not match Red Team keys are reported strictly as
   "Alerts Unmatched to Red Team Ground Truth".
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from graphsentinel.detection.scoring import ScoredEvent, scored_event_sort_key
from graphsentinel.schema.enums import SplitPartition

ALERT_BUDGETS_PER_DAY: tuple[int, ...] = (50, 100, 500, 1000)

# Authoritative full-partition matched Red Team counts from Decision D4 Table 1.1
D4_AUTHORITATIVE_PARTITION_POSITIVES: dict[SplitPartition, int] = {
    SplitPartition.TRAIN: 50,
    SplitPartition.VAL: 266,
    SplitPartition.TEST: 307,
}


@dataclass(frozen=True, slots=True)
class BudgetEvaluationResult:
    """Evaluation metrics for a specific alert budget K."""

    k_per_day: int
    total_budget_alerts: int
    matched_positives_detected: int
    total_partition_positives: int
    recall_at_k: float
    unmatched_alerts_count: int
    candidates_positive_count: int = 0
    candidate_recall_at_k: float = 0.0
    is_partial_evaluation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_per_day": self.k_per_day,
            "total_budget_alerts": self.total_budget_alerts,
            "matched_positives_detected": self.matched_positives_detected,
            "total_partition_positives": self.total_partition_positives,
            "recall_at_k": round(self.recall_at_k, 4),
            "unmatched_alerts_count": self.unmatched_alerts_count,
            "candidates_positive_count": self.candidates_positive_count,
            "candidate_recall_at_k": round(self.candidate_recall_at_k, 4),
            "is_partial_evaluation": self.is_partial_evaluation,
        }


@dataclass(frozen=True, slots=True)
class PositiveRankDistribution:
    """Rank distribution statistics for verified known positives."""

    total_positives: int
    positives_ranked: int
    mean_rank: float
    median_rank: float
    mrr: float  # Mean Reciprocal Rank
    percentile_90_rank: float
    percentile_99_rank: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_positives": self.total_positives,
            "positives_ranked": self.positives_ranked,
            "mean_rank": round(self.mean_rank, 2),
            "median_rank": round(self.median_rank, 2),
            "mrr": round(self.mrr, 6),
            "percentile_90_rank": round(self.percentile_90_rank, 2),
            "percentile_99_rank": round(self.percentile_99_rank, 2),
        }


@dataclass(frozen=True, slots=True)
class PartitionEvaluationReport:
    """Complete evaluation report for a chronological partition."""

    split: SplitPartition
    model_name: str
    total_candidate_events: int
    total_partition_positives: int
    candidates_positive_count: int
    is_partial_evaluation: bool
    num_days: int
    budget_results: dict[int, BudgetEvaluationResult]
    rank_distribution: PositiveRankDistribution

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split.name,
            "model_name": self.model_name,
            "total_candidate_events": self.total_candidate_events,
            "total_partition_positives": self.total_partition_positives,
            "candidates_positive_count": self.candidates_positive_count,
            "is_partial_evaluation": self.is_partial_evaluation,
            "num_days": self.num_days,
            "budget_results": {k: res.to_dict() for k, res in self.budget_results.items()},
            "rank_distribution": self.rank_distribution.to_dict(),
        }


def evaluate_partition_scores(
    scored_events: list[ScoredEvent],
    ground_truth_keys: set[tuple[int, str, str, str]],
    split: SplitPartition,
    budgets_per_day: tuple[int, ...] = ALERT_BUDGETS_PER_DAY,
    authoritative_partition_positives: int | None = None,
    is_partial_evaluation: bool = False,
) -> PartitionEvaluationReport:
    """Evaluate scored events for a chronological partition under predefined alert budgets.

    Evaluates Recall@K (top-K alerts per day) and positive rank distributions.

    Args:
        scored_events: List of ScoredEvent objects for this partition.
        ground_truth_keys: Set of (time, src_user, src_computer, dst_computer) keys.
        split: SplitPartition (TRAIN, VAL, TEST).
        budgets_per_day: Sequence of daily alert budgets K.
        authoritative_partition_positives: Authoritative full-partition ground-truth denominator
            (e.g., 266 for Validation, 307 for Test). If None, defaults to D4 authoritative
            counts if full evaluation, or candidate positive count if not provided.
        is_partial_evaluation: Explicit flag marking whether this evaluation was run on a
            truncated or partial candidate stream.
    """
    if not scored_events:
        raise ValueError("Cannot evaluate empty scored events list")

    model_name = scored_events[0].model_name
    total_candidates = len(scored_events)

    # 1. Group events by calendar day
    events_by_day: dict[int, list[ScoredEvent]] = defaultdict(list)
    for ev in scored_events:
        events_by_day[ev.day_index].append(ev)

    days = sorted(events_by_day.keys())
    num_days = max(1, len(days))

    # 2. Count ground truth positives present in this partition's candidates
    candidate_keys = {ev.primary_key for ev in scored_events}
    partition_positives = ground_truth_keys.intersection(candidate_keys)
    candidates_pos_count = len(partition_positives)

    # Determine authoritative denominator: preserve D4 authoritative counts
    if authoritative_partition_positives is not None:
        total_pos = authoritative_partition_positives
    elif split in D4_AUTHORITATIVE_PARTITION_POSITIVES:
        total_pos = D4_AUTHORITATIVE_PARTITION_POSITIVES[split]
    else:
        total_pos = candidates_pos_count

    # Distinguish partial evaluation: if candidates_pos_count < total_pos or explicitly flagged
    is_partial = is_partial_evaluation or (candidates_pos_count < total_pos)

    # 3. Sort each day's events by score descending with deterministic tie-breaking
    budget_detected: dict[int, set[tuple[int, str, str, str]]] = {k: set() for k in budgets_per_day}
    budget_alert_counts: dict[int, int] = {k: 0 for k in budgets_per_day}

    for day in days:
        day_events = sorted(events_by_day[day], key=scored_event_sort_key)
        for k in budgets_per_day:
            top_k_events = day_events[:k]
            budget_alert_counts[k] += len(top_k_events)
            for ev in top_k_events:
                if ev.primary_key in partition_positives:
                    budget_detected[k].add(ev.primary_key)

    # 4. Construct BudgetEvaluationResult for each K
    budget_results: dict[int, BudgetEvaluationResult] = {}
    for k in budgets_per_day:
        det = len(budget_detected[k])
        recall = float(det) / float(total_pos) if total_pos > 0 else 0.0
        cand_recall = (
            float(det) / float(candidates_pos_count) if candidates_pos_count > 0 else 0.0
        )
        alerts = budget_alert_counts[k]
        budget_results[k] = BudgetEvaluationResult(
            k_per_day=k,
            total_budget_alerts=alerts,
            matched_positives_detected=det,
            total_partition_positives=total_pos,
            recall_at_k=recall,
            unmatched_alerts_count=alerts - det,
            candidates_positive_count=candidates_pos_count,
            candidate_recall_at_k=cand_recall,
            is_partial_evaluation=is_partial,
        )

    # 5. Global rank distribution across all partition candidates
    # Sort entire partition by score descending with deterministic tie-breaking
    all_sorted = sorted(scored_events, key=scored_event_sort_key)
    positive_ranks: list[int] = []
    reciprocal_ranks: list[float] = []

    for rank_idx, ev in enumerate(all_sorted, start=1):
        if ev.primary_key in partition_positives:
            positive_ranks.append(rank_idx)
            reciprocal_ranks.append(1.0 / float(rank_idx))

    if positive_ranks:
        ranks_arr = np.array(positive_ranks, dtype=float)
        mean_r = float(np.mean(ranks_arr))
        median_r = float(np.median(ranks_arr))
        mrr = float(np.mean(reciprocal_ranks))
        p90 = float(np.percentile(ranks_arr, 90))
        p99 = float(np.percentile(ranks_arr, 99))
    else:
        mean_r = median_r = mrr = p90 = p99 = 0.0

    rank_dist = PositiveRankDistribution(
        total_positives=total_pos,
        positives_ranked=len(positive_ranks),
        mean_rank=mean_r,
        median_rank=median_r,
        mrr=mrr,
        percentile_90_rank=p90,
        percentile_99_rank=p99,
    )

    return PartitionEvaluationReport(
        split=split,
        model_name=model_name,
        total_candidate_events=total_candidates,
        total_partition_positives=total_pos,
        candidates_positive_count=candidates_pos_count,
        is_partial_evaluation=is_partial,
        num_days=num_days,
        budget_results=budget_results,
        rank_distribution=rank_dist,
    )
