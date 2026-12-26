"""Standardizer fitting driver for temporal heterogeneous GNNs.

Implements Phase 4.3 standardizer fitting protocol under Decision D4 and Architectural Decision A10:
- Samples 25,000 deterministic training query events from [0, 691200) with fixed seed 42.
- Uses causal neighbor sampling with fanouts [15, 10].
- Fits per-relation edge statistics exclusively via EdgeFeatureStandardizer.fit_from_subgraphs().
- Never uses raw update() calls in the driver.
- Strictly rejects any observation at or beyond train_end_time (691,200s).
- Preserves independent statistics for all six directed relations.
- Records sampling counts, per-relation observations, and provenance metadata.
- Serializes fitted parameters with schema versioning and bitwise reproducibility.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sized
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.features.edge_standardizer import (
    EDGE_FEATURE_NAMES,
    SCHEMA_VERSION,
    TRAIN_END_TIME,
    EdgeFeatureStandardizer,
)
from graphsentinel.graph.builder import HeteroGraphBuilder
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor
from graphsentinel.training.seeds import build_seeds_from_slice_np
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import BinaryEventBatchIterator


def compute_stratified_sample_indices(
    total_events: int,
    num_samples: int = 25000,
    seed: int = 42,
) -> list[int]:
    """Deterministically select up to num_samples indices stratified across [0, total_events).

    Partitions [0, total_events) into num_samples contiguous blocks and draws exactly one
    index per block using random.Random(seed). Guarantees identical indices regardless of
    whether the source is streamed from raw auth text or binary shards.
    """
    if total_events < 0:
        raise ValueError(f"total_events must be non-negative, got {total_events}")
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if total_events == 0 or num_samples == 0:
        return []
    if total_events <= num_samples:
        return list(range(total_events))

    rng = random.Random(int(seed))
    indices: list[int] = []
    for j in range(num_samples):
        start = (j * total_events) // num_samples
        end = ((j + 1) * total_events) // num_samples
        indices.append(start + rng.randrange(end - start))
    return indices


def count_training_logon_events(
    source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
    train_end_time: float = TRAIN_END_TIME,
) -> int:
    """Count exact eligible training LOGON events strictly inside [0, train_end_time)."""
    if isinstance(source, BinaryEventBatchIterator):
        return source.count_eligible_events()

    event_iterator = ChronologicalEventIterator(
        source=source,
        max_time=int(train_end_time),
        enforce_chronological=True,
    )
    count = 0
    for _ in event_iterator:
        count += 1
    return count


@dataclass
class StandardizerFitConfig:
    """Configuration parameters for the standardizer fitting protocol."""

    num_query_events: int = 25000
    seed: int = 42
    fanout: list[int] = field(default_factory=lambda: [15, 10])
    train_end_time: float = TRAIN_END_TIME
    batch_size: int = 64
    compact_tracker: bool = True
    e_subbatch_target: int | None = 90_000
    emergency_max_nodes: int | None = None
    emergency_max_edges: int | None = None
    total_train_events: int | None = None


@dataclass
class StandardizerFitResult:
    """Result of standardizer fitting protocol including fitted instance and provenance."""

    standardizer: EdgeFeatureStandardizer
    events_sampled: int
    subgraphs_generated: int
    relation_counts: dict[str, int]
    fit_provenance: dict[str, Any]

    def save(self, path: str | Path) -> None:
        """Serialize fitted standardizer and provenance to disk."""
        self.standardizer.save(path)


def _iter_timestamp_batches(
    source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
    max_time: int,
    max_batch_size: int,
) -> Iterator[tuple[float, list[tuple[int, Any]], bool]]:
    if isinstance(source, BinaryEventBatchIterator):
        yield from source.iter_timestamp_batches(max_batch_size=max_batch_size)
        return
    event_iterator = ChronologicalEventIterator(
        source=source,
        max_time=max_time,
        enforce_chronological=True,
    )
    yield from event_iterator.iter_timestamp_batches(max_batch_size=max_batch_size)


def _generate_causal_subgraphs(
    source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
    config: StandardizerFitConfig,
    tracker: TemporalGraphTracker,
    builder: HeteroGraphBuilder | None,
    sampler: HeteroNeighborSampler,
    extractor: AnchorExtractor,
    target_indices: set[int] | None = None,
    telemetry: dict[str, Any] | None = None,
) -> Iterator[CausalNeighborSubgraph]:
    """Stream causal neighborhood subgraphs around stratified training query events.

    Strictly satisfies:
    - query_time < config.train_end_time.
    - All [0, train_end_time) events replay chronologically into causal tracker history.
    - Selected query events sampled strictly BEFORE committing current timestamp batch.
    - Deterministic index schedule using seed 42 across full interval [0, train_end_time).
    """
    global_idx = 0
    active_chunk_ts: float | None = None
    chunk_idx_at_t = 0

    for timestamp, event_list, is_last in _iter_timestamp_batches(
        source=source,
        max_time=int(config.train_end_time),
        max_batch_size=config.batch_size,
    ):
        if active_chunk_ts is None or timestamp != active_chunk_ts:
            active_chunk_ts = timestamp
            chunk_idx_at_t = 0
        current_chunk_idx = chunk_idx_at_t

        anchors: list[TrainingAnchor] = extractor.extract_batch(event_list)

        # Stage ALL events at timestamp t for chronological replay
        selected_anchors: list[TrainingAnchor] = []
        for a in anchors:
            tracker.stage_event(
                t=timestamp,
                user=a.user,
                src_host=a.src_host,
                dst_host=a.dst_host,
            )
            if target_indices is None or global_idx in target_indices:
                selected_anchors.append(a)
            global_idx += 1

        if (
            selected_anchors
            and tracker.committed_generation > 0
            and tracker.last_committed_time >= 0
        ):
            full_graph = None if tracker.compact_mode else builder.build_as_of(timestamp)  # type: ignore[union-attr]
            use_tracker = tracker if tracker.compact_mode else None

            selected_triples_np = np.asarray(
                [(sa.user_id, sa.src_host_id, sa.dst_host_id) for sa in selected_anchors],
                dtype=np.int64,
            )

            for sub_items, subgraph in sample_subbatches_with_midpoint_split(
                items=range(len(selected_anchors)),
                sampler=sampler,
                build_seeds_fn=lambda sub_indices, sel=selected_triples_np: (
                    build_seeds_from_slice_np(sub_indices, sel)
                ),
                query_time=timestamp,
                full_graph=full_graph,
                tracker=use_tracker,
                e_subbatch_target=config.e_subbatch_target,
                emergency_max_nodes=config.emergency_max_nodes,
                emergency_max_edges=config.emergency_max_edges,
                chunk_index=current_chunk_idx,
            ):
                if telemetry is not None:
                    telemetry["events_sampled"] += len(sub_items)
                    telemetry["subgraphs_generated"] += 1
                    min_q = telemetry.get("min_query_time")
                    max_q = telemetry.get("max_query_time")
                    telemetry["min_query_time"] = (
                        timestamp if min_q is None else min(min_q, timestamp)
                    )
                    telemetry["max_query_time"] = (
                        timestamp if max_q is None else max(max_q, timestamp)
                    )
                yield subgraph

        chunk_idx_at_t += 1
        # Commit current timestamp once sampling for this batch slice completes
        if is_last:
            tracker.commit_timestamp_batch(timestamp)
            active_chunk_ts = None
            chunk_idx_at_t = 0


def fit_standardizer_from_stream(
    source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
    config: StandardizerFitConfig | None = None,
    output_path: str | Path | None = None,
) -> StandardizerFitResult:
    """Execute reproducible training-only edge feature standardizer fitting.

    Protocol:
    1. Resolves exact training LOGON count N_train inside [0, train_end_time).
    2. Computes unified deterministic 25,000-query stratified index schedule (seed 42).
    3. Replays all training events chronologically into compact causal graph state G_<t.
    4. Streams sampled causal subgraphs directly into Welford accumulation (O(1) RAM).
    5. Finalizes per-relation Z-score normalization parameters across all 6 relations.
    6. Persists fitted parameters to output_path if provided.
    """
    cfg = config or StandardizerFitConfig()

    if cfg.total_train_events is not None:
        n_train = int(cfg.total_train_events)
    else:
        n_train = count_training_logon_events(source, train_end_time=cfg.train_end_time)

    # Reject non-reusable single-pass iterators if pre-counting exhausted them without Sized
    if isinstance(source, Iterator) and not isinstance(source, Sized):
        raise TypeError(
            "Single-pass iterator passed without config.total_train_events; "
            "pass a file path, BinaryEventBatchIterator, Sequence, or set total_train_events."
        )

    sample_indices = compute_stratified_sample_indices(
        total_events=n_train,
        num_samples=cfg.num_query_events,
        seed=cfg.seed,
    )
    target_indices = set(sample_indices)

    tracker = TemporalGraphTracker(compact_mode=cfg.compact_tracker)
    builder = None if cfg.compact_tracker else HeteroGraphBuilder(tracker)
    sampler = HeteroNeighborSampler(
        fanout=cfg.fanout,
        max_nodes=None,
        max_edges=None,
        seed=cfg.seed,
    )
    extractor = AnchorExtractor(tracker)
    standardizer = EdgeFeatureStandardizer(
        train_end_time=cfg.train_end_time,
    )

    fit_provenance: dict[str, Any] = {
        "protocol": "Phase_6_1_Stratified_Streaming_Standardizer",
        "sampling_schedule": "uniform_contiguous_block_seed42",
        "target_query_events": cfg.num_query_events,
        "total_train_logon_events": n_train,
        "scheduled_indices_count": len(sample_indices),
        "events_sampled": 0,
        "subgraphs_generated": 0,
        "actual_subgraphs_sampled": 0,
        "min_query_time": None,
        "max_query_time": None,
        "seed": cfg.seed,
        "fanout": list(cfg.fanout),
        "train_end_time": cfg.train_end_time,
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(EDGE_FEATURE_NAMES),
    }

    subgraph_gen = _generate_causal_subgraphs(
        source=source,
        config=cfg,
        tracker=tracker,
        builder=builder,
        sampler=sampler,
        extractor=extractor,
        target_indices=target_indices,
        telemetry=fit_provenance,
    )

    def _counting_stream() -> Iterator[CausalNeighborSubgraph]:
        for sg in subgraph_gen:
            fit_provenance["actual_subgraphs_sampled"] += 1
            yield sg

    # Streaming Welford fitting: zero materialization of all subgraphs in memory
    standardizer.fit_from_subgraphs(
        subgraphs=_counting_stream(),
        fit_provenance=fit_provenance,
    )

    relation_counts = {
        str(rel): int(getattr(standardizer, f"count_{rel[0]}__{rel[1]}__{rel[2]}").item())
        for rel in ALL_RELATIONS
    }

    result = StandardizerFitResult(
        standardizer=standardizer,
        events_sampled=int(fit_provenance["events_sampled"]),
        subgraphs_generated=int(fit_provenance["subgraphs_generated"]),
        relation_counts=relation_counts,
        fit_provenance=fit_provenance,
    )

    if output_path is not None:
        result.save(output_path)

    return result
