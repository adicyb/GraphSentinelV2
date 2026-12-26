"""Negative candidate generation for contrastive training.

Implements Phase 4.3 negative candidate orchestration under Architectural Decision A10:
- Integrates accepted NegativeSampler.
- Generates sampled-unobserved negative candidate events S(e) = f(h_user, h_src_host, h_dst_host).
- Supports UNIFORM and DEGREE_AWARE sampling strategies.
- Supports configurable K >= 1 negatives per observed anchor.
- Enforces strict collision rejection against pre-update committed history G_<t.
- Quarantines candidate generation from future events and evaluation labels.
- Preserves accurate terminology: sampled-unobserved candidates are NOT verified benign.
"""

from __future__ import annotations

from typing import Any, Sequence

from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeBatch,
    NegativeSampler,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.rng_state import (
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.training.anchors import TrainingAnchor


class TrainingNegativeGenerator:
    """Orchestrates negative candidate generation for training anchors."""

    def __init__(
        self,
        tracker: TemporalGraphTracker,
        num_negatives: int = 1,
        strategy: NegativeSamplingStrategy = NegativeSamplingStrategy.UNIFORM,
        corruption_mode: CorruptionMode = CorruptionMode.DST_HOST,
        mixed_branches: tuple[CorruptionMode, CorruptionMode] = (
            CorruptionMode.DST_HOST,
            CorruptionMode.SRC_HOST,
        ),
        max_collision_retries: int = 5,
        degree_power: float = 0.75,
        seed: int = 42,
        rng_backend: str = TORCH_LEGACY_BACKEND,
        rng_algorithm: str = TORCH_GENERATOR_ALGORITHM,
    ) -> None:
        """Initialize negative candidate generator.

        Args:
            tracker: TemporalGraphTracker holding committed causal graph history.
            num_negatives: Number of negative candidates to sample per positive anchor (K >= 1).
            strategy: Sampling strategy (UNIFORM or DEGREE_AWARE).
            corruption_mode: Corruption mode (DST_HOST, SRC_HOST, USER, or MIXED).
            mixed_branches: Corruption branch pair when mode is MIXED.
            max_collision_retries: Maximum attempts to resample colliding candidate.
            degree_power: Exponent for degree-aware frequency weighting.
            seed: Deterministic RNG seed for isolated generator.
            rng_backend: Negative sampler backend ('torch_legacy' or 'batched_neg_v1').
            rng_algorithm: Negative sampler RNG algorithm identifier.
        """
        if num_negatives < 1:
            raise ValueError(f"num_negatives must be at least 1, got {num_negatives}")

        self.tracker = tracker
        self.num_negatives = num_negatives
        self.strategy = (
            NegativeSamplingStrategy(strategy)
            if isinstance(strategy, str)
            else strategy
        )
        self.corruption_mode = (
            CorruptionMode(corruption_mode)
            if isinstance(corruption_mode, str)
            else corruption_mode
        )
        self.mixed_branches = (
            CorruptionMode(mixed_branches[0]),
            CorruptionMode(mixed_branches[1]),
        )
        self.sampler = NegativeSampler(
            tracker=tracker,
            degree_power=degree_power,
            max_collision_retries=max_collision_retries,
            seed=seed,
            rng_backend=rng_backend,
            rng_algorithm=rng_algorithm,
        )

    @property
    def metrics(self) -> Any:
        """Return metrics from underlying NegativeSampler."""
        return self.sampler.metrics

    def reset_tracker(self, tracker: TemporalGraphTracker) -> None:
        """Rebind tracker for a new chronological epoch while preserving sampler RNG state."""
        self.tracker = tracker
        self.sampler.tracker = tracker
        self.sampler._cached_deg_key = None
        self.sampler._cached_deg_weights = None

    def generate_negatives(
        self,
        anchors: Sequence[TrainingAnchor],
        query_time: float,
    ) -> tuple[list[TrainingAnchor], NegativeBatch]:
        """Generate sampled-unobserved negatives for a batch of anchors.

        Args:
            anchors: Sequence of observed TrainingAnchor instances.
            query_time: Query timestamp t. Only history < t is queried.

        Returns:
            Tuple of (accepted_anchors, negative_batch).
            Anchors dropped due to cold start or retry exhaustion are filtered out.
        """
        if not anchors:
            empty_batch = self.sampler.sample_negatives_for_batch(
                pos_triples=[],
                query_time=query_time,
                strategy=self.strategy,
                num_negatives=self.num_negatives,
                corrupt_entity=self.corruption_mode,
                mixed_branches=self.mixed_branches,
            )
            return [], empty_batch

        pos_triples = [a.triple for a in anchors]
        neg_batch = self.sampler.sample_negatives_for_batch(
            pos_triples=pos_triples,
            query_time=query_time,
            strategy=self.strategy,
            num_negatives=self.num_negatives,
            corrupt_entity=self.corruption_mode,
            mixed_branches=self.mixed_branches,
        )

        accepted_indices = neg_batch.pos_indices.tolist()
        accepted_anchors = [anchors[i] for i in accepted_indices]

        return accepted_anchors, neg_batch
