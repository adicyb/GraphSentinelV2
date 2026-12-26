"""Validation loop and alert-budget evaluation without gradient updates.

Implements Phase 4.4 validation under Methodological Decision D4 and Decision A10:
- Evaluates model in strict torch.no_grad() / eval() mode without gradient updates.
- Computes unsupervised contrastive validation loss over validation batches.
- When validation ground truth keys are provided, computes alert-budget Recall@K for
  predefined budgets K in {50, 100, 500, 1000} alerts/day using authoritative denominator (266).
- Strictly rejects conventional PR-AUC, true precision, and true FPR (Methodological Decision D4).
- Quarantines test set completely: validates exclusively on Validation partition [691200, 1036800)s.
- Validation labels never modify features, graph construction, or training decisions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.evaluation.budget_eval import (
    ALERT_BUDGETS_PER_DAY,
    D4_AUTHORITATIVE_PARTITION_POSITIVES,
    PartitionEvaluationReport,
)
from graphsentinel.evaluation.streaming_eval import StreamingPartitionEvaluator
from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.sampler import (
    HeteroNeighborSampler,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gnn_base import BaseHeteroGNN, TripartiteEventScoringHead
from graphsentinel.models.loss import MarginRankingLoss
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.collator import (
    TemporalTrainingBatch,
    extract_batch_node_embeddings,
    map_triples_to_local,
)
from graphsentinel.training.seeds import build_seeds_from_slice_np
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    resolve_vectorized_slice_entities,
)
from graphsentinel.utils.chronological import (
    D4_SPLIT_BOUNDARIES,
    VAL_END_TIME,
    VAL_START_TIME,
)


@dataclass(frozen=True)
class ValidationResult:
    """Summary of validation or evaluation metrics."""

    epoch: int
    val_loss: float | None
    recall_at_50: float | None = None
    recall_at_100: float | None = None
    recall_at_500: float | None = None
    recall_at_1000: float | None = None
    mrr: float | None = None
    mean_rank: float | None = None
    total_val_events: int = 0
    report: PartitionEvaluationReport | None = None
    daily_breakdown: dict[int, dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        d: dict[str, Any] = {
            "epoch": self.epoch,
            "val_loss": round(self.val_loss, 6) if self.val_loss is not None else None,
            "recall_at_50": (
                round(self.recall_at_50, 4) if self.recall_at_50 is not None else None
            ),
            "recall_at_100": (
                round(self.recall_at_100, 4) if self.recall_at_100 is not None else None
            ),
            "recall_at_500": (
                round(self.recall_at_500, 4) if self.recall_at_500 is not None else None
            ),
            "recall_at_1000": (
                round(self.recall_at_1000, 4) if self.recall_at_1000 is not None else None
            ),
            "mrr": round(self.mrr, 6) if self.mrr is not None else None,
            "mean_rank": round(self.mean_rank, 2) if self.mean_rank is not None else None,
            "total_val_events": self.total_val_events,
        }
        if self.report is not None:
            d["budget_report"] = self.report.to_dict()
        if self.daily_breakdown is not None:
            d["daily_breakdown"] = dict(self.daily_breakdown)
        return d


class ValidationEvaluator:
    """Orchestrates validation & test evaluation without gradient updates under Decision D4."""

    def __init__(
        self,
        budgets_per_day: tuple[int, ...] = ALERT_BUDGETS_PER_DAY,
        authoritative_val_positives: int = D4_AUTHORITATIVE_PARTITION_POSITIVES[SplitPartition.VAL],
    ) -> None:
        self.budgets_per_day = budgets_per_day
        self.authoritative_val_positives = authoritative_val_positives

    @torch.no_grad()
    def evaluate_contrastive_batches(
        self,
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
        batches: Iterable[TemporalTrainingBatch],
        loss_fn: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[float | None, list[ScoredEvent]]:
        """Evaluate pre-collated validation batches without gradient updates."""
        model.eval()
        scoring_head.eval()

        if loss_fn is None:
            loss_fn = MarginRankingLoss(margin=1.0)

        total_loss = 0.0
        batch_count = 0
        scored_events: list[ScoredEvent] = []

        dev = torch.device(device) if isinstance(device, str) else device
        model_name = type(model).__name__

        for batch in batches:
            if batch.batch_size == 0:
                continue

            if batch.query_time < VAL_START_TIME or batch.query_time >= VAL_END_TIME:
                raise ValueError(
                    f"Validation time boundary violation: batch query_time {batch.query_time} "
                    f"is outside D4 validation window [{VAL_START_TIME}, {VAL_END_TIME})."
                )

            batch = batch.to(dev)
            pos_emb, neg_emb = extract_batch_node_embeddings(model, batch)

            s_pos = scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])
            b = batch.batch_size
            k = batch.num_negatives
            dim = model.hidden_dim
            if k == 1:
                s_neg = scoring_head(neg_emb[0], neg_emb[1], neg_emb[2])
            else:
                flat_u = neg_emb[0].view(b * k, dim)
                flat_s = neg_emb[1].view(b * k, dim)
                flat_d = neg_emb[2].view(b * k, dim)
                s_neg = scoring_head(flat_u, flat_s, flat_d).view(b, k)

            loss = loss_fn(s_pos, s_neg)
            total_loss += float(loss.item())
            batch_count += 1

            s_pos_cpu = s_pos.squeeze(-1).cpu().tolist()
            for anchor, score_val in zip(batch.anchor_events, s_pos_cpu, strict=False):
                auth_ev = AuthEvent(
                    time=int(anchor.query_time),
                    src_user=anchor.user,
                    dst_user=anchor.user,
                    src_computer=anchor.src_host,
                    dst_computer=anchor.dst_host,
                    auth_type=anchor.auth_type,
                    logon_type=anchor.logon_type,
                    orientation="LogOn",
                    result=anchor.result,
                )
                scored_ev = ScoredEvent.from_event(
                    event=auth_ev,
                    model_name=model_name,
                    score=-float(score_val),
                    score_direction="higher_is_more_anomalous",
                )
                scored_events.append(scored_ev)

        mean_loss = total_loss / batch_count if batch_count > 0 else None
        return mean_loss, scored_events

    @torch.no_grad()
    def evaluate_validation(
        self,
        epoch: int,
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
        batches: Sequence[TemporalTrainingBatch] | Iterable[TemporalTrainingBatch],
        loss_fn: nn.Module | None = None,
        val_ground_truth_keys: set[tuple[int, str, str, str]] | None = None,
        device: torch.device | str = "cpu",
        temp_dir: str | Path | None = None,
    ) -> ValidationResult:
        """Execute validation on pre-collated batches using StreamingPartitionEvaluator."""
        model.eval()
        scoring_head.eval()
        if loss_fn is None:
            loss_fn = MarginRankingLoss(margin=1.0)

        dev = torch.device(device) if isinstance(device, str) else device
        model_name = type(model).__name__

        total_loss = 0.0
        batch_count = 0
        total_events = 0

        stream_eval: StreamingPartitionEvaluator | None = None
        if val_ground_truth_keys is not None:
            stream_eval = StreamingPartitionEvaluator(
                split=SplitPartition.VAL,
                model_name=model_name,
                ground_truth_keys=val_ground_truth_keys,
                budgets_per_day=self.budgets_per_day,
                authoritative_partition_positives=self.authoritative_val_positives,
                temp_dir=temp_dir,
            )

        try:
            for batch in batches:
                if batch.batch_size == 0:
                    continue

                if batch.query_time < VAL_START_TIME or batch.query_time >= VAL_END_TIME:
                    raise ValueError(
                        f"Validation time boundary violation: batch query_time {batch.query_time} "
                        f"is outside D4 validation window [{VAL_START_TIME}, {VAL_END_TIME})."
                    )

                batch = batch.to(dev)
                pos_emb, neg_emb = extract_batch_node_embeddings(model, batch)
                s_pos = scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])

                b = batch.batch_size
                k = batch.num_negatives
                dim = model.hidden_dim
                if k == 1:
                    s_neg = scoring_head(neg_emb[0], neg_emb[1], neg_emb[2])
                else:
                    s_neg = scoring_head(
                        neg_emb[0].view(b * k, dim),
                        neg_emb[1].view(b * k, dim),
                        neg_emb[2].view(b * k, dim),
                    ).view(b, k)

                loss = loss_fn(s_pos, s_neg)
                total_loss += float(loss.item())
                batch_count += 1

                s_pos_cpu = s_pos.squeeze(-1).cpu().tolist()
                total_events += len(batch.anchor_events)

                if stream_eval is not None:
                    for anchor, score_val in zip(batch.anchor_events, s_pos_cpu, strict=True):
                        t_int = int(anchor.query_time)
                        stream_eval.add_scored_record(
                            time=t_int,
                            src_user=anchor.user,
                            src_computer=anchor.src_host,
                            dst_computer=anchor.dst_host,
                            score=-float(score_val),
                            event_id=f"{model_name}_{t_int}_{anchor.user}_{anchor.src_host}_{anchor.dst_host}",
                        )

            mean_loss = total_loss / batch_count if batch_count > 0 else None

            r50 = r100 = r500 = r1000 = mrr = mean_rank = None
            report: PartitionEvaluationReport | None = None
            daily_breakdown: dict[int, dict[str, Any]] | None = None

            if stream_eval is not None and total_events > 0:
                report = stream_eval.finalize()
                daily_breakdown = stream_eval.get_daily_breakdown()
                r50 = report.budget_results[50].recall_at_k if 50 in report.budget_results else None
                r100 = (
                    report.budget_results[100].recall_at_k if 100 in report.budget_results else None
                )
                r500 = (
                    report.budget_results[500].recall_at_k if 500 in report.budget_results else None
                )
                r1000 = (
                    report.budget_results[1000].recall_at_k
                    if 1000 in report.budget_results
                    else None
                )
                mrr = report.rank_distribution.mrr
                mean_rank = report.rank_distribution.mean_rank

            return ValidationResult(
                epoch=epoch,
                val_loss=mean_loss,
                recall_at_50=r50,
                recall_at_100=r100,
                recall_at_500=r500,
                recall_at_1000=r1000,
                mrr=mrr,
                mean_rank=mean_rank,
                total_val_events=total_events,
                report=report,
                daily_breakdown=daily_breakdown,
            )
        finally:
            if stream_eval is not None:
                stream_eval.cleanup()

    @torch.no_grad()
    def evaluate_partition_streaming(
        self,
        epoch: int,
        split: SplitPartition,
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
        event_source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
        tracker: TemporalGraphTracker,
        sampler: HeteroNeighborSampler,
        ground_truth_keys: set[tuple[int, str, str, str]] | None,
        batch_size: int = 128,
        min_time: int | None = None,
        max_time: int | None = None,
        max_events: int | None = None,
        e_subbatch_target: int | None = 90_000,
        emergency_max_nodes: int | None = None,
        emergency_max_edges: int | None = None,
        authoritative_partition_positives: int | None = None,
        device: torch.device | str = "cpu",
        temp_dir: str | Path | None = None,
    ) -> ValidationResult:
        """Score ALL eligible LOGON candidates in a partition (cold-start complete).

        Decoupled from NegativeSampler so zero candidates (including cold-start unseen users
        and hosts) are silently dropped. Enforces strict causal pre-commit scoring and
        bounded-memory StreamingPartitionEvaluator ranking.
        """
        if split not in (SplitPartition.VAL, SplitPartition.TEST):
            raise ValueError(
                "Streaming GNN evaluation supports SplitPartition.VAL or "
                f"SplitPartition.TEST, got {split}"
            )

        if split == SplitPartition.VAL:
            bound_start = D4_SPLIT_BOUNDARIES.val_start_time
            bound_end = D4_SPLIT_BOUNDARIES.val_end_time
        else:
            bound_start = D4_SPLIT_BOUNDARIES.test_start_time
            bound_end = D4_SPLIT_BOUNDARIES.test_end_time
        eff_min = int(min_time) if min_time is not None else bound_start
        eff_max = int(max_time) if max_time is not None else bound_end
        if eff_min < bound_start or eff_max > bound_end or eff_min >= eff_max:
            raise ValueError(
                f"Evaluation window [{eff_min}, {eff_max}) violates D4 boundary "
                f"[{bound_start}, {bound_end}) for split {split.value}."
            )

        model.eval()
        scoring_head.eval()
        dev = torch.device(device) if isinstance(device, str) else device
        model_name = type(model).__name__

        def _iter_eval_chunks() -> (
            Iterator[tuple[float, np.ndarray, tuple[list[str], list[str], list[str]], bool]]
        ):
            if isinstance(event_source, BinaryEventBatchIterator):
                cache_to_u = np.full(len(event_source.users), -1, dtype=np.int64)
                cache_to_h = np.full(len(event_source.hosts), -1, dtype=np.int64)
                for vec_slice in event_source.iter_vectorized_timestamp_slices(
                    max_batch_size=batch_size
                ):
                    ts = vec_slice.timestamp
                    if ts < eff_min or ts >= eff_max:
                        raise ValueError(
                            f"Evaluation timestamp boundary violation: t={ts} "
                            f"outside [{eff_min}, {eff_max})."
                        )
                    u_tids, s_tids, d_tids, u_strs, s_strs, d_strs = (
                        resolve_vectorized_slice_entities(
                            tracker=tracker,
                            cache_users=event_source.users,
                            cache_hosts=event_source.hosts,
                            cache_to_tracker_u=cache_to_u,
                            cache_to_tracker_h=cache_to_h,
                            vec_slice=vec_slice,
                        )
                    )
                    cand_triples_np = np.stack((u_tids, s_tids, d_tids), axis=1)
                    yield (
                        ts,
                        cand_triples_np,
                        (u_strs, s_strs, d_strs),
                        vec_slice.is_last_for_timestamp,
                    )
                return

            chron_it = ChronologicalEventIterator(
                source=event_source,
                min_time=eff_min,
                max_time=eff_max,
                enforce_chronological=True,
                max_events=max_events,
            )
            for timestamp, event_list, is_last_for_timestamp in chron_it.iter_timestamp_batches(
                max_batch_size=batch_size
            ):
                if timestamp < eff_min or timestamp >= eff_max:
                    raise ValueError(
                        f"Evaluation timestamp boundary violation: t={timestamp} "
                        f"outside [{eff_min}, {eff_max})."
                    )
                n_cand = len(event_list)
                cand_triples_np = np.empty((n_cand, 3), dtype=np.int64)
                u_strs: list[str] = []
                s_strs: list[str] = []
                d_strs: list[str] = []
                for idx, (_, ev) in enumerate(event_list):
                    u_id = tracker.indexer.intern_user(ev.src_user)
                    s_id = tracker.indexer.intern_host(ev.src_computer)
                    d_id = tracker.indexer.intern_host(ev.dst_computer)
                    tracker.stage_event(
                        t=timestamp,
                        user=ev.src_user,
                        src_host=ev.src_computer,
                        dst_host=ev.dst_computer,
                    )
                    cand_triples_np[idx, 0] = u_id
                    cand_triples_np[idx, 1] = s_id
                    cand_triples_np[idx, 2] = d_id
                    u_strs.append(ev.src_user)
                    s_strs.append(ev.src_computer)
                    d_strs.append(ev.dst_computer)
                yield (
                    timestamp,
                    cand_triples_np,
                    (u_strs, s_strs, d_strs),
                    is_last_for_timestamp,
                )

        auth_pos = (
            authoritative_partition_positives
            if authoritative_partition_positives is not None
            else (
                self.authoritative_val_positives
                if split == SplitPartition.VAL
                else D4_AUTHORITATIVE_PARTITION_POSITIVES[split]
            )
        )

        stream_eval: StreamingPartitionEvaluator | None = None
        if ground_truth_keys is not None:
            stream_eval = StreamingPartitionEvaluator(
                split=split,
                model_name=model_name,
                ground_truth_keys=ground_truth_keys,
                budgets_per_day=self.budgets_per_day,
                authoritative_partition_positives=auth_pos,
                temp_dir=temp_dir,
            )

        use_compact = getattr(tracker, "compact_mode", False)
        builder = None if use_compact else HeteroGraphBuilder(tracker)
        total_events = 0
        if hasattr(sampler, "begin_epoch"):
            sampler.begin_epoch(epoch)
        active_chunk_ts: float | None = None
        chunk_idx_at_t = 0

        try:
            for timestamp, cand_triples_np, (u_strs, s_strs, d_strs), is_last_for_timestamp in (
                _iter_eval_chunks()
            ):
                if active_chunk_ts is None or timestamp != active_chunk_ts:
                    active_chunk_ts = timestamp
                    chunk_idx_at_t = 0
                current_chunk_idx = chunk_idx_at_t

                n_cand = int(cand_triples_np.shape[0])
                if n_cand > 0:
                    snapshot = None if use_compact else builder.build_as_of(timestamp)  # type: ignore[union-attr]
                    use_tracker = tracker if use_compact else None

                    for sub_indices, subgraph in sample_subbatches_with_midpoint_split(
                        items=range(n_cand),
                        sampler=sampler,
                        build_seeds_fn=lambda sub_indices, c=cand_triples_np: (
                            build_seeds_from_slice_np(sub_indices, c)
                        ),
                        query_time=timestamp,
                        full_graph=snapshot,
                        tracker=use_tracker,
                        e_subbatch_target=e_subbatch_target,
                        emergency_max_nodes=emergency_max_nodes,
                        emergency_max_edges=emergency_max_edges,
                        chunk_index=current_chunk_idx,
                    ):
                        sg_data = subgraph.subgraph_data
                        if isinstance(sub_indices, range) and sub_indices.step == 1:
                            lo, hi = sub_indices.start, sub_indices.stop
                            val_global = torch.from_numpy(cand_triples_np[lo:hi])
                            idx_iter: Iterable[int] = range(lo, hi)
                            n_sub = hi - lo
                        else:
                            idx_list = list(sub_indices)
                            val_global = torch.from_numpy(cand_triples_np[idx_list])
                            idx_iter = idx_list
                            n_sub = len(idx_list)
                        val_local = map_triples_to_local(
                            sg_data[NODE_USER].node_id,
                            sg_data[NODE_HOST].node_id,
                            val_global,
                            role_prefix="Validation candidate",
                        ).to(dev)
                        local_u = val_local[:, 0].contiguous()
                        local_s = val_local[:, 1].contiguous()
                        local_d = val_local[:, 2].contiguous()

                        sg_dev = _subgraph_to_device(subgraph, dev)
                        h_u, h_s, h_d = model(
                            sg_dev,
                            user_indices=local_u,
                            src_host_indices=local_s,
                            dst_host_indices=local_d,
                        )
                        s_pos = scoring_head(h_u, h_s, h_d).squeeze(-1)
                        anom_scores = (-s_pos).detach().cpu().tolist()

                        total_events += n_sub
                        if stream_eval is not None:
                            t_int = int(timestamp)
                            for row_i, sc in zip(idx_iter, anom_scores, strict=True):
                                sc_f = float(sc)
                                if not math.isfinite(sc_f):
                                    raise ValueError(
                                        f"Non-finite anomaly score during streaming eval: {sc_f}"
                                    )
                                u_s = u_strs[row_i]
                                src_s = s_strs[row_i]
                                dst_s = d_strs[row_i]
                                stream_eval.add_scored_record(
                                    time=t_int,
                                    src_user=u_s,
                                    src_computer=src_s,
                                    dst_computer=dst_s,
                                    score=sc_f,
                                    event_id=f"{model_name}_{t_int}_{u_s}_{src_s}_{dst_s}",
                                )

                chunk_idx_at_t += 1
                if is_last_for_timestamp:
                    tracker.commit_timestamp_batch(timestamp)
                    active_chunk_ts = None
                    chunk_idx_at_t = 0

            r50 = r100 = r500 = r1000 = mrr = mean_rank = None
            report: PartitionEvaluationReport | None = None
            daily_breakdown: dict[int, dict[str, Any]] | None = None

            if stream_eval is not None and total_events > 0:
                report = stream_eval.finalize()
                daily_breakdown = stream_eval.get_daily_breakdown()
                r50 = report.budget_results[50].recall_at_k if 50 in report.budget_results else None
                r100 = (
                    report.budget_results[100].recall_at_k if 100 in report.budget_results else None
                )
                r500 = (
                    report.budget_results[500].recall_at_k if 500 in report.budget_results else None
                )
                r1000 = (
                    report.budget_results[1000].recall_at_k
                    if 1000 in report.budget_results
                    else None
                )
                mrr = report.rank_distribution.mrr
                mean_rank = report.rank_distribution.mean_rank

            return ValidationResult(
                epoch=epoch,
                val_loss=None,
                recall_at_50=r50,
                recall_at_100=r100,
                recall_at_500=r500,
                recall_at_1000=r1000,
                mrr=mrr,
                mean_rank=mean_rank,
                total_val_events=total_events,
                report=report,
                daily_breakdown=daily_breakdown,
            )
        finally:
            if stream_eval is not None:
                stream_eval.cleanup()


def _subgraph_to_device(subgraph: Any, device: torch.device) -> Any:
    """Move a CausalNeighborSubgraph to target device safely."""
    from graphsentinel.graph.sampler import CausalNeighborSubgraph

    if device.type == "cpu":
        return subgraph
    gpu_data = subgraph.subgraph_data.to(device)
    gpu_seeds = {k: v.to(device) for k, v in subgraph.seed_node_dict.items()}
    return CausalNeighborSubgraph(
        subgraph_data=gpu_data,
        seed_node_dict=gpu_seeds,
        batch_size=subgraph.batch_size,
        query_time=subgraph.query_time,
        tracker_instance_id=subgraph.tracker_instance_id,
        committed_generation=subgraph.committed_generation,
        fanout=subgraph.fanout,
        seed=subgraph.seed,
    )
