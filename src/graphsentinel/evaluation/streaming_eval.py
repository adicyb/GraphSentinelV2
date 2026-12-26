"""Exact bounded-memory streaming evaluator matching canonical budget evaluation.

Implements Phase 5.1 Stage 3 under Decision D4 and Phase 4.5.0 deterministic tie-breaking:
- Computes exact daily top-K alert budgets via bounded per-day selection buffers.
- Computes exact partition-wide PositiveRankDistribution via disk-spilled chunk scanning
  (or external chunked merge-sort when positive counts are large).
- Never retains all ScoredEvent objects or full candidate key sets in RAM.
- Rejects non-finite scores and incompatible score directions.
"""

from __future__ import annotations

import heapq
import math
import os
import pickle
import shutil
import tempfile
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.evaluation.budget_eval import (
    ALERT_BUDGETS_PER_DAY,
    D4_AUTHORITATIVE_PARTITION_POSITIVES,
    BudgetEvaluationResult,
    PartitionEvaluationReport,
    PositiveRankDistribution,
)
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.utils.chronological import time_to_day

SortKey6 = tuple[float, int, str, str, str, str]
PrimaryKey4 = tuple[int, str, str, str]

_RAM_BACKED_FS_TYPES: frozenset[str] = frozenset({"tmpfs", "ramfs"})
DEFAULT_MIN_FULL_EVAL_SPILL_BYTES: int = 4 * 1024 * 1024 * 1024  # 4.0 GiB


def detect_filesystem_type(path: str | Path) -> str | None:
    """Return the mounted Linux filesystem type for ``path``, or ``None`` if unavailable."""
    mounts_path = Path("/proc/self/mounts")
    if not mounts_path.exists():
        return None
    resolved = Path(path).resolve()
    best_mount = ""
    best_fstype: str | None = None
    try:
        content = mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    target_str = str(resolved)
    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = parts[1].replace("\\040", " ")
        fstype = parts[2]
        if target_str == mount_point or target_str.startswith(
            mount_point.rstrip("/") + "/"
        ):
            if len(mount_point) > len(best_mount):
                best_mount = mount_point
                best_fstype = fstype
    return best_fstype


def validate_spill_directory(
    temp_dir: str | Path,
    *,
    min_free_bytes: int = DEFAULT_MIN_FULL_EVAL_SPILL_BYTES,
    reject_tmpfs: bool = True,
) -> Path:
    """Create and validate a persistent, writable spill directory with adequate free space.

    Args:
        temp_dir: Target base directory for StreamingPartitionEvaluator spill chunks.
        min_free_bytes: Minimum required free bytes on the target filesystem.
        reject_tmpfs: Reject RAM-backed filesystems (``tmpfs`` / ``ramfs``) when True.

    Raises:
        ValueError: If ``temp_dir`` resides on RAM-backed tmpfs (when ``reject_tmpfs=True``).
        OSError: If directory cannot be created, is not writable, or lacks free space.
    """
    target = Path(temp_dir)
    target.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()

    fstype = detect_filesystem_type(resolved)
    if reject_tmpfs and fstype is not None and fstype.lower() in _RAM_BACKED_FS_TYPES:
        raise ValueError(
            f"Evaluation spill directory '{resolved}' is backed by '{fstype}' (RAM-backed). "
            "Configure an NVMe/disk-backed directory via --eval-temp-dir for full-D4 evaluation."
        )

    usage = shutil.disk_usage(resolved)
    if usage.free < min_free_bytes:
        free_gib = usage.free / (1024**3)
        req_gib = min_free_bytes / (1024**3)
        raise OSError(
            f"Insufficient free space in spill directory '{resolved}': "
            f"{free_gib:.2f} GiB free < required {req_gib:.2f} GiB."
        )

    # Probe write/unlink permission immediately before streaming millions of rows.
    fd, probe_name = tempfile.mkstemp(prefix=".gs_spill_probe_", dir=str(resolved))
    try:
        os.close(fd)
    finally:
        Path(probe_name).unlink(missing_ok=True)

    return resolved


@dataclass(frozen=True, slots=True)
class DailyBudgetSummary:
    """Per-day detection summary alongside pooled partition evaluation."""

    day_index: int
    candidate_rows: int
    positives_in_day: int
    budget_metrics: dict[int, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "day_index": self.day_index,
            "candidate_rows": self.candidate_rows,
            "positives_in_day": self.positives_in_day,
            "budget_metrics": {k: dict(v) for k, v in self.budget_metrics.items()},
        }


class StreamingPartitionEvaluator:
    """Bounded-memory exact equivalent of evaluate_partition_scores().

    Produces bit-identical PartitionEvaluationReport outputs without keeping all
    ScoredEvent objects or full candidate_keys sets in memory.
    """

    def __init__(
        self,
        split: SplitPartition,
        model_name: str,
        ground_truth_keys: set[PrimaryKey4],
        budgets_per_day: tuple[int, ...] = ALERT_BUDGETS_PER_DAY,
        authoritative_partition_positives: int | None = None,
        is_partial_evaluation: bool = False,
        temp_dir: str | Path | None = None,
        spill_chunk_size: int = 250_000,
        max_direct_positives: int = 50_000,
    ) -> None:
        if spill_chunk_size <= 0:
            raise ValueError(f"spill_chunk_size must be positive, got {spill_chunk_size}")
        if max_direct_positives <= 0:
            raise ValueError(
                f"max_direct_positives must be positive, got {max_direct_positives}"
            )

        self.split = split
        self.model_name = model_name
        self.ground_truth_keys = ground_truth_keys
        self.budgets_per_day = tuple(int(k) for k in budgets_per_day)
        self.authoritative_partition_positives = authoritative_partition_positives
        self.is_partial_evaluation = is_partial_evaluation
        self.spill_chunk_size = int(spill_chunk_size)
        self.max_direct_positives = int(max_direct_positives)

        self._k_max = max(self.budgets_per_day) if self.budgets_per_day else 0
        self._prune_threshold = max(2 * self._k_max, 2048) if self._k_max > 0 else 0

        self._total_candidates: int = 0
        self._partition_positives: set[PrimaryKey4] = set()
        self._day_candidate_counts: dict[int, int] = defaultdict(int)
        self._day_positive_keys: dict[int, set[PrimaryKey4]] = defaultdict(set)

        # Bounded per-day top-K_max buffer storing (sort_key, seq_idx, primary_key)
        self._day_buffers: dict[int, list[tuple[SortKey6, int, PrimaryKey4]]] = defaultdict(list)
        self._day_worst_key: dict[int, tuple[SortKey6, int]] = {}

        # Positive records retained in memory: (sort_key, seq_idx, primary_key)
        self._positive_records: list[tuple[SortKey6, int, PrimaryKey4]] = []

        # Compact non-positive records for exact global rank distribution:
        # (neg_score, time, src_user, src_computer, dst_computer, eid_or_none, seq_idx)
        self._non_pos_buffer: list[tuple[float, int, str, str, str, str | None, int]] = []
        self._spill_files: list[Path] = []
        self._custom_temp_dir = Path(temp_dir) if temp_dir is not None else None
        self._tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
        self._finalized: bool = False
        self._last_report: PartitionEvaluationReport | None = None
        self._daily_breakdown: dict[int, DailyBudgetSummary] | None = None

    def _ensure_spill_dir(self) -> Path:
        if self._tmp_ctx is None:
            parent_dir: str | None = None
            if self._custom_temp_dir is not None:
                self._custom_temp_dir.mkdir(parents=True, exist_ok=True)
                parent_dir = str(self._custom_temp_dir)
            self._tmp_ctx = tempfile.TemporaryDirectory(
                prefix="gs_eval_spill_", dir=parent_dir
            )
        return Path(self._tmp_ctx.name)

    def cleanup(self) -> None:
        """Remove all temporary spill files and per-instance directory cleanly."""
        for p in self._spill_files:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        self._spill_files.clear()
        if self._tmp_ctx is not None:
            self._tmp_ctx.cleanup()
            self._tmp_ctx = None

    def __enter__(self) -> StreamingPartitionEvaluator:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.cleanup()

    def _resolve_sort_key(
        self,
        neg_score: float,
        t: int,
        u: str,
        s: str,
        d: str,
        eid_or_none: str | None,
    ) -> SortKey6:
        eid = eid_or_none if eid_or_none is not None else f"{self.model_name}_{t}_{u}_{s}_{d}"
        return (neg_score, t, u, s, d, eid)

    def _spill_non_pos_buffer(self) -> None:
        if not self._non_pos_buffer:
            return
        spill_dir = self._ensure_spill_dir()
        chunk_path = spill_dir / f"non_pos_chunk_{len(self._spill_files):06d}.pkl"
        with open(chunk_path, "wb") as f:
            pickle.dump(self._non_pos_buffer, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._spill_files.append(chunk_path)
        self._non_pos_buffer.clear()

    def add_scored_record(
        self,
        time: int,
        src_user: str,
        src_computer: str,
        dst_computer: str,
        score: float,
        event_id: str | None = None,
        score_direction: str = "higher_is_more_anomalous",
    ) -> None:
        """Ingest one scored candidate row using bounded memory."""
        if self._finalized:
            raise RuntimeError("Cannot add events after finalize() has been called")
        if score_direction != "higher_is_more_anomalous":
            raise ValueError(
                f"Unsupported score_direction '{score_direction}'; "
                "expected 'higher_is_more_anomalous'"
            )

        score_f = float(score)
        if not math.isfinite(score_f):
            raise ValueError(f"Non-finite anomaly score encountered: {score_f}")

        t = int(time)
        day_idx = time_to_day(t)
        pk: PrimaryKey4 = (t, src_user, src_computer, dst_computer)
        seq_idx = self._total_candidates
        self._total_candidates += 1
        self._day_candidate_counts[day_idx] += 1

        eid_resolved = (
            event_id
            if (event_id is not None and event_id != "")
            else f"{self.model_name}_{t}_{src_user}_{src_computer}_{dst_computer}"
        )
        neg_score = -score_f
        sort_key: SortKey6 = (neg_score, t, src_user, src_computer, dst_computer, eid_resolved)

        # 1. Track daily top-K_max buffer
        if self._k_max > 0:
            worst = self._day_worst_key.get(day_idx)
            if worst is None or (sort_key, seq_idx) < worst:
                buf = self._day_buffers[day_idx]
                buf.append((sort_key, seq_idx, pk))
                if len(buf) >= self._prune_threshold:
                    buf.sort(key=lambda item: (item[0], item[1]))
                    del buf[self._k_max :]
                    self._day_worst_key[day_idx] = (buf[-1][0], buf[-1][1])

        # 2. Track positives vs non-positives for exact partition rank distribution
        if pk in self.ground_truth_keys:
            self._partition_positives.add(pk)
            self._day_positive_keys[day_idx].add(pk)
            self._positive_records.append((sort_key, seq_idx, pk))
        else:
            default_eid = f"{self.model_name}_{t}_{src_user}_{src_computer}_{dst_computer}"
            compact_eid = None if eid_resolved == default_eid else eid_resolved
            self._non_pos_buffer.append(
                (neg_score, t, src_user, src_computer, dst_computer, compact_eid, seq_idx)
            )
            if len(self._non_pos_buffer) >= self.spill_chunk_size:
                self._spill_non_pos_buffer()

    def add_event(self, event: ScoredEvent) -> None:
        """Ingest a ScoredEvent instance."""
        self.add_scored_record(
            time=event.time,
            src_user=event.src_user,
            src_computer=event.src_computer,
            dst_computer=event.dst_computer,
            score=event.score,
            event_id=event.event_id,
            score_direction=event.score_direction,
        )

    def add_events(self, events: Iterable[ScoredEvent]) -> None:
        """Ingest an iterable of ScoredEvent instances."""
        for ev in events:
            self.add_event(ev)

    def add_auth_batch(
        self,
        events: list[AuthEvent],
        scores: np.ndarray | list[float],
        event_ids: list[str] | None = None,
    ) -> None:
        """Ingest a batch of AuthEvent candidates paired with anomaly scores."""
        if len(events) != len(scores):
            raise ValueError(
                f"Batch length mismatch: {len(events)} events vs {len(scores)} scores"
            )
        if event_ids is not None and len(event_ids) != len(events):
            raise ValueError(
                f"Batch length mismatch: {len(events)} events vs {len(event_ids)} event_ids"
            )
        scores_list = scores.tolist() if isinstance(scores, np.ndarray) else list(scores)
        if event_ids is None:
            for ev, sc in zip(events, scores_list, strict=True):
                self.add_scored_record(
                    time=ev.time,
                    src_user=ev.src_user,
                    src_computer=ev.src_computer,
                    dst_computer=ev.dst_computer,
                    score=sc,
                )
        else:
            for ev, sc, eid in zip(events, scores_list, event_ids, strict=True):
                self.add_scored_record(
                    time=ev.time,
                    src_user=ev.src_user,
                    src_computer=ev.src_computer,
                    dst_computer=ev.dst_computer,
                    score=sc,
                    event_id=eid,
                )

    def _compute_positive_ranks_direct(self) -> list[int]:
        """Exact positive ranks when P <= max_direct_positives using bisect_left."""
        pos_sorted = sorted(self._positive_records, key=lambda item: (item[0], item[1]))
        pos_full_keys: list[tuple[SortKey6, int]] = [(r[0], r[1]) for r in pos_sorted]
        num_pos = len(pos_full_keys)
        worst_pos_key = pos_full_keys[-1]
        worst_pos_neg_score = worst_pos_key[0][0]
        preceding_non_pos = [0] * (num_pos + 1)

        def _process_chunk(
            chunk: list[tuple[float, int, str, str, str, str | None, int]],
        ) -> None:
            for neg_score, t, u, s, d, eid_or_none, seq_idx in chunk:
                if neg_score > worst_pos_neg_score:
                    continue
                sk = self._resolve_sort_key(neg_score, t, u, s, d, eid_or_none)
                full_k = (sk, seq_idx)
                if full_k > worst_pos_key:
                    continue
                idx = bisect_left(pos_full_keys, full_k)
                preceding_non_pos[idx] += 1

        _process_chunk(self._non_pos_buffer)
        self._non_pos_buffer.clear()

        for chunk_path in self._spill_files:
            with open(chunk_path, "rb") as f:
                chunk = pickle.load(f)  # noqa: S301
            _process_chunk(chunk)

        ranks: list[int] = []
        cum_non_pos = 0
        for i in range(num_pos):
            cum_non_pos += preceding_non_pos[i]
            ranks.append(1 + i + cum_non_pos)
        return ranks

    def _iter_sorted_run(self, run_path: Path) -> Iterator[tuple[SortKey6, int, bool]]:
        with open(run_path, "rb") as f:
            run_data: list[tuple[SortKey6, int, bool]] = pickle.load(f)  # noqa: S301
        yield from run_data

    def _compute_positive_ranks_external_merge(self) -> list[int]:
        """Exact external merge-sort fallback when P > max_direct_positives."""
        sorted_runs: list[Path] = []
        spill_dir = self._ensure_spill_dir()

        # Convert buffered and spilled non-positives into sorted run files
        def _write_sorted_non_pos_run(
            raw_chunk: list[tuple[float, int, str, str, str, str | None, int]],
        ) -> None:
            if not raw_chunk:
                return
            items = [
                (self._resolve_sort_key(ns, t, u, s, d, eid), seq, False)
                for ns, t, u, s, d, eid, seq in raw_chunk
            ]
            items.sort(key=lambda x: (x[0], x[1]))
            run_path = spill_dir / f"sorted_run_{len(sorted_runs):06d}.pkl"
            with open(run_path, "wb") as f:
                pickle.dump(items, f, protocol=pickle.HIGHEST_PROTOCOL)
            sorted_runs.append(run_path)

        _write_sorted_non_pos_run(self._non_pos_buffer)
        self._non_pos_buffer.clear()

        for chunk_path in self._spill_files:
            with open(chunk_path, "rb") as f:
                raw_chunk = pickle.load(f)  # noqa: S301
            _write_sorted_non_pos_run(raw_chunk)

        pos_items = sorted(
            [(r[0], r[1], True) for r in self._positive_records],
            key=lambda x: (x[0], x[1]),
        )
        iterators: list[Iterator[tuple[SortKey6, int, bool]]] = [
            iter(pos_items),
            *(self._iter_sorted_run(p) for p in sorted_runs),
        ]

        ranks: list[int] = []
        for rank_idx, (_, _, is_pos) in enumerate(
            heapq.merge(*iterators, key=lambda x: (x[0], x[1])),
            start=1,
        ):
            if is_pos:
                ranks.append(rank_idx)

        for p in sorted_runs:
            try:
                p.unlink()
            except OSError:
                pass

        return ranks

    def finalize(self) -> PartitionEvaluationReport:
        """Finalize streaming metrics and return exact PartitionEvaluationReport."""
        if self._finalized and self._last_report is not None:
            return self._last_report

        if self._total_candidates == 0:
            self.cleanup()
            raise ValueError("Cannot evaluate empty scored events list")

        try:
            days = sorted(self._day_candidate_counts.keys())
            num_days = max(1, len(days))

            candidates_pos_count = len(self._partition_positives)
            if self.authoritative_partition_positives is not None:
                total_pos = self.authoritative_partition_positives
            elif self.split in D4_AUTHORITATIVE_PARTITION_POSITIVES:
                total_pos = D4_AUTHORITATIVE_PARTITION_POSITIVES[self.split]
            else:
                total_pos = candidates_pos_count

            is_partial = self.is_partial_evaluation or (candidates_pos_count < total_pos)

            # 1. Exact Daily Top-K Evaluation
            budget_detected: dict[int, set[PrimaryKey4]] = {k: set() for k in self.budgets_per_day}
            budget_alert_counts: dict[int, int] = {k: 0 for k in self.budgets_per_day}
            daily_breakdown: dict[int, DailyBudgetSummary] = {}

            for day in days:
                buf = self._day_buffers.get(day, [])
                buf.sort(key=lambda item: (item[0], item[1]))
                top_k_max = buf[: self._k_max] if self._k_max > 0 else []

                day_pos_keys = self._day_positive_keys.get(day, set())
                day_pos_total = len(day_pos_keys)
                day_budget_metrics: dict[int, dict[str, Any]] = {}

                for k in self.budgets_per_day:
                    top_k = top_k_max[:k] if k > 0 else []
                    budget_alert_counts[k] += len(top_k)
                    day_detected_keys: set[PrimaryKey4] = set()
                    for _, _, pk in top_k:
                        if pk in self._partition_positives:
                            budget_detected[k].add(pk)
                            day_detected_keys.add(pk)
                    day_det_count = len(day_detected_keys)
                    day_recall = (
                        float(day_det_count) / float(day_pos_total)
                        if day_pos_total > 0
                        else None
                    )
                    day_budget_metrics[k] = {
                        "alerts_selected": len(top_k),
                        "positives_detected": day_det_count,
                        "positives_in_day": day_pos_total,
                        "daily_recall_at_k": (
                            round(day_recall, 4) if day_recall is not None else None
                        ),
                    }

                daily_breakdown[day] = DailyBudgetSummary(
                    day_index=day,
                    candidate_rows=self._day_candidate_counts[day],
                    positives_in_day=day_pos_total,
                    budget_metrics=day_budget_metrics,
                )

            budget_results: dict[int, BudgetEvaluationResult] = {}
            for k in self.budgets_per_day:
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

            # 2. Exact Global Positive Rank Distribution
            num_pos_rows = len(self._positive_records)
            if num_pos_rows == 0:
                positive_ranks: list[int] = []
            elif num_pos_rows <= self.max_direct_positives:
                positive_ranks = self._compute_positive_ranks_direct()
            else:
                positive_ranks = self._compute_positive_ranks_external_merge()

            if positive_ranks:
                ranks_arr = np.array(positive_ranks, dtype=float)
                reciprocal_ranks = [1.0 / float(r) for r in positive_ranks]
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

            report = PartitionEvaluationReport(
                split=self.split,
                model_name=self.model_name,
                total_candidate_events=self._total_candidates,
                total_partition_positives=total_pos,
                candidates_positive_count=candidates_pos_count,
                is_partial_evaluation=is_partial,
                num_days=num_days,
                budget_results=budget_results,
                rank_distribution=rank_dist,
            )
            self._finalized = True
            self._last_report = report
            self._daily_breakdown = daily_breakdown
            return report
        finally:
            self.cleanup()

    def get_daily_breakdown(self) -> dict[int, dict[str, Any]]:
        """Return per-day candidate counts, positives present, and daily Recall@K."""
        if not self._finalized:
            self.finalize()
        assert self._daily_breakdown is not None
        return {day: summary.to_dict() for day, summary in sorted(self._daily_breakdown.items())}
