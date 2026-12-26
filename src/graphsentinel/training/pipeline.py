"""End-to-end temporal training data pipeline orchestrator.

Implements Phase 4.3 pipeline under Architectural Decision A10 and Methodological Decision D4:
- Coordinates ChronologicalEventIterator, TemporalGraphTracker, HeteroGraphBuilder,
  HeteroNeighborSampler, NegativeSampler, and TemporalBatchCollator.
- Strictly adheres to the Revision 3 Atomic Timestamp-Batch Causality Invariant:
  1. For query events at timestamp t, samples only historical observations with t_e < t.
  2. Scores/samples all events at timestamp t against pre-update graph state G_<t.
  3. Events sharing timestamp t do not influence one another during sampling.
  4. After all events at timestamp t have been sampled, commits the entire timestamp batch.
  5. Advances to the next timestamp.
- Quarantines pipeline completely from Red Team labels (Rule L1 / Decision D4).
- Provides streaming, memory-bounded mini-batch iteration with telemetry.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeBatch,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.rng_state import (
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
)
from graphsentinel.graph.sampler import (
    HeteroNeighborSampler,
    NeighborSamplingStrategy,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor
from graphsentinel.training.collator import TemporalBatchCollator, TemporalTrainingBatch
from graphsentinel.training.negatives import TrainingNegativeGenerator
from graphsentinel.training.seeds import build_seeds_from_slice_np
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    build_training_anchors_from_slice,
    resolve_vectorized_slice_entities,
)
from graphsentinel.training.telemetry import PipelineTelemetry
from graphsentinel.utils.chronological import (
    TRAIN_END_TIME,
    TRAIN_START_TIME,
)


@dataclass
class PipelineConfig:
    """Configuration parameters for the temporal training data pipeline."""

    batch_size: int = 64
    fanout: list[int] = field(default_factory=lambda: [15, 10])
    num_negatives: int = 1
    negative_strategy: NegativeSamplingStrategy = NegativeSamplingStrategy.UNIFORM
    neighbor_strategy: NeighborSamplingStrategy = NeighborSamplingStrategy.UNIFORM
    corruption_mode: CorruptionMode = CorruptionMode.DST_HOST
    mixed_branches: tuple[CorruptionMode, CorruptionMode] = (
        CorruptionMode.DST_HOST,
        CorruptionMode.SRC_HOST,
    )
    max_collision_retries: int = 5
    degree_power: float = 0.75
    seed: int = 42
    min_time: int = TRAIN_START_TIME
    max_time: int = TRAIN_END_TIME
    max_events: int | None = None
    device: str = "cpu"
    skip_empty_batches: bool = True
    compact_tracker: bool = True
    max_nodes: int | None = None
    max_edges: int | None = None
    e_subbatch_target: int | None = 90_000
    emergency_max_nodes: int | None = None
    emergency_max_edges: int | None = None
    neg_rng_backend: str = TORCH_LEGACY_BACKEND
    neg_rng_algorithm: str = TORCH_GENERATOR_ALGORITHM


class TemporalTrainingDataPipeline:
    """Orchestrates streaming data iteration, negative sampling, and neighborhood expansion."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        tracker: TemporalGraphTracker | None = None,
    ) -> None:
        """Initialize pipeline with configuration and optional pre-existing tracker."""
        self.config = config or PipelineConfig()
        self.tracker = (
            tracker
            if tracker is not None
            else TemporalGraphTracker(compact_mode=self.config.compact_tracker)
        )
        self.builder = HeteroGraphBuilder(self.tracker)
        self.sampler = HeteroNeighborSampler(
            fanout=self.config.fanout,
            max_nodes=self.config.max_nodes,
            max_edges=self.config.max_edges,
            seed=self.config.seed,
            strategy=self.config.neighbor_strategy,
        )
        self.neg_generator = TrainingNegativeGenerator(
            tracker=self.tracker,
            num_negatives=self.config.num_negatives,
            strategy=self.config.negative_strategy,
            corruption_mode=self.config.corruption_mode,
            mixed_branches=self.config.mixed_branches,
            max_collision_retries=self.config.max_collision_retries,
            degree_power=self.config.degree_power,
            seed=self.config.seed,
            rng_backend=self.config.neg_rng_backend,
            rng_algorithm=self.config.neg_rng_algorithm,
        )
        self.extractor = AnchorExtractor(self.tracker)
        self.collator = TemporalBatchCollator()
        self.telemetry = PipelineTelemetry()

    def reset_epoch_tracker(
        self, tracker: TemporalGraphTracker | None = None
    ) -> TemporalGraphTracker:
        """Reset causal graph state for a fresh chronological epoch while keeping sampler RNGs."""
        new_tracker = (
            tracker
            if tracker is not None
            else TemporalGraphTracker(compact_mode=self.config.compact_tracker)
        )
        self.tracker = new_tracker
        self.builder = HeteroGraphBuilder(new_tracker)
        self.extractor = AnchorExtractor(new_tracker)
        self.neg_generator.reset_tracker(new_tracker)
        if hasattr(self.sampler, "advance_stream_pass"):
            self.sampler.advance_stream_pass()
        self.telemetry = PipelineTelemetry()
        return new_tracker

    def _iter_staged_anchor_chunks(
        self,
        event_iterator: ChronologicalEventIterator | BinaryEventBatchIterator,
    ) -> Iterator[tuple[float, int, list[TrainingAnchor], bool]]:
        """Yield staged per-timestamp chunks, avoiding AuthEvent objects for binary shards."""
        if isinstance(event_iterator, BinaryEventBatchIterator):
            cache_to_u = np.full(len(event_iterator.users), -1, dtype=np.int64)
            cache_to_h = np.full(len(event_iterator.hosts), -1, dtype=np.int64)
            for vec_slice in event_iterator.iter_vectorized_timestamp_slices(
                max_batch_size=self.config.batch_size
            ):
                u_tids, s_tids, d_tids, u_strs, s_strs, d_strs = (
                    resolve_vectorized_slice_entities(
                        tracker=self.tracker,
                        cache_users=event_iterator.users,
                        cache_hosts=event_iterator.hosts,
                        cache_to_tracker_u=cache_to_u,
                        cache_to_tracker_h=cache_to_h,
                        vec_slice=vec_slice,
                    )
                )
                anchors = build_training_anchors_from_slice(
                    tracker=self.tracker,
                    vec_slice=vec_slice,
                    u_tids=u_tids,
                    s_tids=s_tids,
                    d_tids=d_tids,
                    u_strs=u_strs,
                    s_strs=s_strs,
                    d_strs=d_strs,
                )
                yield (
                    vec_slice.timestamp,
                    len(vec_slice),
                    anchors,
                    vec_slice.is_last_for_timestamp,
                )
            return

        for timestamp, event_list, is_last_for_timestamp in event_iterator.iter_timestamp_batches(
            max_batch_size=self.config.batch_size
        ):
            anchors = self.extractor.extract_batch(event_list)
            for a in anchors:
                self.tracker.stage_event(
                    t=timestamp,
                    user=a.user,
                    src_host=a.src_host,
                    dst_host=a.dst_host,
                )
            yield timestamp, len(event_list), anchors, is_last_for_timestamp

    def stream_batches(
        self,
        source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
    ) -> Iterator[TemporalTrainingBatch]:
        """Stream causally validated training batches from raw, cached, or synthetic sources."""
        event_iterator: ChronologicalEventIterator | BinaryEventBatchIterator = (
            source
            if isinstance(source, BinaryEventBatchIterator)
            else ChronologicalEventIterator(
                source=source,
                min_time=self.config.min_time,
                max_time=self.config.max_time,
                enforce_chronological=True,
                max_events=self.config.max_events,
            )
        )

        # Stream events grouped by exact integer timestamp
        active_chunk_ts: float | None = None
        chunk_idx_at_t = 0
        for timestamp, raw_count, anchors, is_last_for_timestamp in (
            self._iter_staged_anchor_chunks(event_iterator)
        ):
            if active_chunk_ts is None or timestamp != active_chunk_ts:
                active_chunk_ts = timestamp
                chunk_idx_at_t = 0
            current_chunk_idx = chunk_idx_at_t

            self.telemetry.total_events_read += raw_count
            if self.telemetry.first_query_time is None:
                self.telemetry.first_query_time = timestamp
            self.telemetry.last_query_time = timestamp
            self.telemetry.valid_logon_anchors += len(anchors)

            # 3. Generate sampled-unobserved negatives using pre-update state G_<t
            self.telemetry.attempted_negatives += len(anchors) * self.config.num_negatives
            accepted_anchors, neg_batch = self.neg_generator.generate_negatives(
                anchors=anchors,
                query_time=timestamp,
            )

            # Update negative sampling telemetry
            self.telemetry.collision_retries = (
                self.neg_generator.sampler.metrics.triple_collision_retries
            )
            self.telemetry.exhaustion_dropped_negatives = (
                self.neg_generator.sampler.metrics.exhaustion_dropped_negatives
            )

            num_accepted = len(accepted_anchors)
            self.telemetry.accepted_negatives += num_accepted * self.config.num_negatives

            # 4. Handle batch construction & deterministic same-timestamp midpoint splitting
            if num_accepted > 0:
                use_compact = getattr(self.tracker, "compact_mode", False)
                snapshot = None if use_compact else self.builder.build_as_of(timestamp)
                use_tracker = self.tracker if use_compact else None

                pos_np = neg_batch.pos_triples.detach().cpu().numpy()
                neg_np = neg_batch.neg_triples.detach().cpu().numpy()

                for sub_indices, subgraph in sample_subbatches_with_midpoint_split(
                    items=range(num_accepted),
                    sampler=self.sampler,
                    build_seeds_fn=lambda sub_indices, p=pos_np, n=neg_np: (
                        build_seeds_from_slice_np(sub_indices, p, n)
                    ),
                    query_time=timestamp,
                    full_graph=snapshot,
                    tracker=use_tracker,
                    e_subbatch_target=self.config.e_subbatch_target,
                    emergency_max_nodes=self.config.emergency_max_nodes,
                    emergency_max_edges=self.config.emergency_max_edges,
                    chunk_index=current_chunk_idx,
                ):
                    self.telemetry.subgraphs_sampled += 1
                    if isinstance(sub_indices, range) and sub_indices.step == 1:
                        lo, hi = sub_indices.start, sub_indices.stop
                        sub_anchors = accepted_anchors[lo:hi]
                        sub_pos = neg_batch.pos_triples[lo:hi]
                        sub_neg = neg_batch.neg_triples[lo:hi]
                        if len(neg_batch.corruption_modes) >= hi:
                            sub_modes = neg_batch.corruption_modes[lo:hi]
                        else:
                            sub_modes = [
                                neg_batch.corruption_modes[i]
                                if i < len(neg_batch.corruption_modes)
                                else self.config.corruption_mode.value
                                for i in sub_indices
                            ]
                        if neg_batch.pos_indices.numel() >= hi:
                            sub_pos_idx = neg_batch.pos_indices[lo:hi]
                        else:
                            sub_pos_idx = torch.tensor(
                                [
                                    int(neg_batch.pos_indices[i])
                                    if i < neg_batch.pos_indices.numel()
                                    else i
                                    for i in sub_indices
                                ],
                                dtype=torch.long,
                            )
                    else:
                        idx_list = list(sub_indices)
                        sub_anchors = [accepted_anchors[i] for i in idx_list]
                        idx_t = torch.tensor(idx_list, dtype=torch.long)
                        sub_pos = neg_batch.pos_triples.index_select(0, idx_t)
                        sub_neg = neg_batch.neg_triples.index_select(0, idx_t)
                        sub_modes = [
                            neg_batch.corruption_modes[i]
                            if i < len(neg_batch.corruption_modes)
                            else self.config.corruption_mode.value
                            for i in idx_list
                        ]
                        sub_pos_idx = torch.tensor(
                            [
                                int(neg_batch.pos_indices[i])
                                if i < neg_batch.pos_indices.numel()
                                else i
                                for i in idx_list
                            ],
                            dtype=torch.long,
                        )

                    sub_neg_batch = NegativeBatch(
                        pos_triples=sub_pos,
                        neg_triples=sub_neg,
                        strategy=neg_batch.strategy,
                        num_negatives=neg_batch.num_negatives,
                        corruption_modes=sub_modes,
                        pos_indices=sub_pos_idx,
                    )

                    batch = self.collator.collate(
                        anchors=sub_anchors,
                        neg_batch=sub_neg_batch,
                        subgraph=subgraph,
                    )

                    if self.config.device != "cpu":
                        batch = batch.to(self.config.device)

                    self.telemetry.batches_generated += 1
                    yield batch

            else:
                self.telemetry.empty_batches_generated += 1
                if not self.config.skip_empty_batches:
                    use_compact = getattr(self.tracker, "compact_mode", False)
                    snapshot = None if use_compact else self.builder.build_as_of(timestamp)
                    use_tracker = self.tracker if use_compact else None
                    empty_seeds = {
                        "user": torch.empty(0, dtype=torch.long),
                        "host": torch.empty(0, dtype=torch.long),
                    }
                    subgraph = self.sampler.sample_causal_neighborhood(
                        full_graph=snapshot,
                        seed_nodes=empty_seeds,
                        query_time=timestamp,
                        tracker=use_tracker,
                    )
                    batch = self.collator.collate(
                        anchors=[],
                        neg_batch=neg_batch,
                        subgraph=subgraph,
                    )
                    self.telemetry.batches_generated += 1
                    yield batch

            chunk_idx_at_t += 1
            # 5. Commit timestamp batch ONLY after all sub-batches at timestamp t finish cleanly
            if is_last_for_timestamp:
                self.tracker.commit_timestamp_batch(timestamp)
                active_chunk_ts = None
                chunk_idx_at_t = 0

        # Merge stream metrics into pipeline telemetry
        self.telemetry.skipped_non_logon = event_iterator.metrics.skipped_non_logon
        self.telemetry.skipped_out_of_bounds = event_iterator.metrics.skipped_out_of_bounds
        self.telemetry.skipped_malformed = event_iterator.metrics.skipped_malformed
        self.telemetry.malformed_reasons = dict(event_iterator.metrics.malformed_reasons)
        self.telemetry.finalize()
