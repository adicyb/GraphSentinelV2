"""Negative sampling for contrastive link prediction under Decision A10 and Step 3.2.2.

Generates sampled-unobserved negative authentication events:
    S(e) = f(h_user, h_src_host, h_dst_host)
against pre-update graph state G_<t and historical triples T_<t.

Supported Sampling Strategies:
- UNIFORM: Uniform random corruption over historically active entities.
- DEGREE_AWARE: Frequency-weighted corruption using (R3 in_degree) ** degree_power
  (Mikolov et al., 2013).

Supported Corruption Modes:
- dst_host: Corrupt destination server d -> d' (uncorrupted u, s must be historically active).
- src_host: Corrupt source workstation s -> s' (uncorrupted u, d must be historically active).
- user: Corrupt user account u -> u' (uncorrupted s, d must be historically active).
- mixed: Independent Bernoulli(0.5) draw per event selecting between corruption branches.

Methodological Invariants:
1. Candidate Universe: Strictly pre-timestamp active entity universes (t' < t).
   Excludes uncommitted entities, failed-transaction entities, and current-batch entities.
2. Exact Collision Checking: Tuple key (u, s, d) queried against tracker._triple_history
   strictly prior to t. Collisions resampled up to max_collision_retries (default K=5).
   Exhaustion drops the negative.
3. Cold-Start Observability: Ineligible events dropped without silent rebalancing;
   skip metrics tracked.
4. Isolated Randomness: Pure torch.Generator with explicit seed; zero mutation of global RNG.
5. Strict Label Quarantine: Zero access to Red Team labels or evaluation splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from graphsentinel.graph.rng_state import (
    BATCHED_NEG_BACKEND,
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
    expected_torch_generator_state_bytes,
    serialize_torch_generator_v14,
    validate_backend_algorithm_pair,
    validate_torch_generator_tensor_state,
    validate_v14_sampler_rng_state,
)
from graphsentinel.graph.schema import (
    REL_R1,
    REL_R2,
    REL_R3,
)
from graphsentinel.graph.temporal_tracker import (
    _TRIPLE_NODE_LIMIT,
    TemporalGraphTracker,
    validate_finite_timestamp,
)


class NegativeSamplingStrategy(str, Enum):
    """Sampling distribution strategies for selecting corrupted candidate entities."""

    UNIFORM = "uniform"
    DEGREE_AWARE = "degree_aware"


class CorruptionMode(str, Enum):
    """Entity corruption modes for negative authentication event generation."""

    DST_HOST = "dst_host"
    SRC_HOST = "src_host"
    USER = "user"
    MIXED = "mixed"


@dataclass
class NegativeSamplerMetrics:
    """Telemetry metrics tracking attempted vs. accepted samples and collisions."""

    # Attempted counts
    attempted_dst_corruptions: int = 0
    attempted_src_corruptions: int = 0
    attempted_user_corruptions: int = 0

    # Accepted counts
    accepted_dst_corruptions: int = 0
    accepted_src_corruptions: int = 0
    accepted_user_corruptions: int = 0

    # Cold-start skip metrics by mode and entity type
    skipped_cold_start_dst_due_to_user: int = 0
    skipped_cold_start_dst_due_to_src_host: int = 0
    skipped_cold_start_src_due_to_user: int = 0
    skipped_cold_start_src_due_to_dst_host: int = 0
    skipped_cold_start_user_due_to_src_host: int = 0
    skipped_cold_start_user_due_to_dst_host: int = 0

    # Collision filter metrics
    triple_collision_retries: int = 0
    exhaustion_dropped_negatives: int = 0

    # Sampling strategy tracking
    uniform_negatives_generated: int = 0
    degree_aware_negatives_generated: int = 0

    @property
    def accepted_dst_share(self) -> float:
        """Proportion of accepted negatives that corrupted destination hosts."""
        total = (
            self.accepted_dst_corruptions
            + self.accepted_src_corruptions
            + self.accepted_user_corruptions
        )
        return self.accepted_dst_corruptions / total if total > 0 else 0.0

    @property
    def accepted_src_share(self) -> float:
        """Proportion of accepted negatives that corrupted source hosts."""
        total = (
            self.accepted_dst_corruptions
            + self.accepted_src_corruptions
            + self.accepted_user_corruptions
        )
        return self.accepted_src_corruptions / total if total > 0 else 0.0

    @property
    def accepted_user_share(self) -> float:
        """Proportion of accepted negatives that corrupted users."""
        total = (
            self.accepted_dst_corruptions
            + self.accepted_src_corruptions
            + self.accepted_user_corruptions
        )
        return self.accepted_user_corruptions / total if total > 0 else 0.0


@dataclass(frozen=True)
class NegativeBatch:
    """Batch of positive candidate events paired with sampled unobserved negatives."""

    pos_triples: torch.Tensor
    neg_triples: torch.Tensor
    strategy: NegativeSamplingStrategy
    num_negatives: int
    corruption_modes: list[str] = field(default_factory=list)
    pos_indices: torch.Tensor = field(
        default_factory=lambda: torch.empty(0, dtype=torch.long)
    )


class NegativeSampler:
    """Generates unsupervised sampled unobserved negative events for margin-ranking training."""

    def __init__(
        self,
        tracker: TemporalGraphTracker,
        degree_power: float = 0.75,
        max_collision_retries: int = 5,
        seed: int = 42,
        rng_backend: str = TORCH_LEGACY_BACKEND,
        rng_algorithm: str = TORCH_GENERATOR_ALGORITHM,
    ) -> None:
        """Initialize the negative sampler with an isolated RNG and tracking state.

        Args:
            tracker: TemporalGraphTracker maintaining committed causal graph and triple history.
            degree_power: Exponent for degree-aware frequency weighting (default 0.75).
            max_collision_retries: Maximum attempts to resample a colliding negative (default 5).
            seed: Deterministic random seed for isolated generator.
            rng_backend: Active sampler backend identifier ('torch_legacy' or 'batched_neg_v1').
            rng_algorithm: Active RNG algorithm identifier.
        """
        self.tracker = tracker
        self.degree_power = degree_power
        self.max_collision_retries = max_collision_retries
        self.seed = seed

        self.rng_backend, self.rng_algorithm = validate_backend_algorithm_pair(
            rng_backend, rng_algorithm, require_implemented=True
        )
        if self.rng_backend not in (TORCH_LEGACY_BACKEND, BATCHED_NEG_BACKEND):
            raise ValueError(
                f"NegativeSampler does not support backend '{self.rng_backend}'; "
                f"expected '{TORCH_LEGACY_BACKEND}' or '{BATCHED_NEG_BACKEND}'."
            )

        self.metrics = NegativeSamplerMetrics()

        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(seed)
        self._expected_torch_state_len = expected_torch_generator_state_bytes()
        self._cached_deg_key: tuple[int, int, float] | None = None
        self._cached_deg_weights: torch.Tensor | None = None

    def get_rng_state(self) -> dict[str, Any]:
        """Return structured schema v1.4 RNG state dict for checkpoint serialization."""
        return serialize_torch_generator_v14(
            self._generator,
            seed=self.seed,
            backend=self.rng_backend,
            rng_algorithm=self.rng_algorithm,
        )

    def set_rng_state(self, state: dict[str, Any] | torch.Tensor) -> None:
        """Restore isolated CPU torch.Generator state from v1.4 dict or legacy v1.3 uint8 tensor."""
        if isinstance(state, dict):
            validated = validate_v14_sampler_rng_state(
                state,
                expected_backend=self.rng_backend,
                expected_algorithm=self.rng_algorithm,
                expected_torch_state_len=self._expected_torch_state_len,
            )
            self._generator.set_state(validated["state"])
            if validated.get("seed") is not None:
                self.seed = int(validated["seed"])
            return

        if isinstance(state, torch.Tensor):
            legacy_tensor = validate_torch_generator_tensor_state(
                state,
                expected_len=self._expected_torch_state_len,
                active_backend=self.rng_backend,
                active_algorithm=self.rng_algorithm,
            )
            self._generator.set_state(legacy_tensor)
            return

        raise ValueError(
            f"Invalid neg_sampler_rng_state type {type(state).__name__}: "
            "expected structured v1.4 dict or legacy v1.3 torch.uint8 Tensor."
        )

    def _get_active_entity_universes(
        self, query_time: float
    ) -> tuple[
        list[int],
        set[int],
        list[int],
        set[int],
        list[int],
        set[int],
        dict[int, int],
    ]:
        """Extract strictly pre-timestamp committed active entity universes as-of query_time."""
        if getattr(self.tracker, "compact_mode", False):
            return self.tracker.get_cached_active_universes(query_time)

        edges_r1, _ = self.tracker.edge_history.get_active_edges_as_of(REL_R1, query_time)
        edges_r2, _ = self.tracker.edge_history.get_active_edges_as_of(REL_R2, query_time)
        edges_r3, _ = self.tracker.edge_history.get_active_edges_as_of(REL_R3, query_time)

        # Users: active in R1 (logon_to) or R2 (originates_at)
        user_set = {u for u, _ in edges_r1} | {u for u, _ in edges_r2}
        user_list = sorted(user_set)

        # Destination hosts: received R1 logon or R3 communication
        dst_set = {d for _, d in edges_r1} | {d for _, d in edges_r3}
        dst_list = sorted(dst_set)

        # Source hosts: origin of R2 logon or client in R3 communication
        src_set = {s for _, s in edges_r2} | {s for s, _ in edges_r3}
        src_list = sorted(src_set)

        # R3 in-degrees as-of query_time
        r3_in_degrees: dict[int, int] = {d: 0 for d in dst_list}
        for _, d in edges_r3:
            r3_in_degrees[d] = r3_in_degrees.get(d, 0) + 1

        return (
            user_list,
            user_set,
            dst_list,
            dst_set,
            src_list,
            src_set,
            r3_in_degrees,
        )

    def _get_dst_degree_weights(
        self,
        candidates: list[int],
        weights_dict: dict[int, int],
    ) -> torch.Tensor:
        """Return cached float32 degree-aware weights tensor matching legacy precision."""
        n_candidates = len(candidates)
        cache_key = (
            int(self.tracker.committed_generation),
            n_candidates,
            float(self.degree_power),
        )
        if self._cached_deg_key == cache_key and self._cached_deg_weights is not None:
            return self._cached_deg_weights

        deg_power = self.degree_power
        weights = [
            max(1.0, float(weights_dict.get(h, 0))) ** deg_power
            for h in candidates
        ]
        weights_tensor = torch.tensor(weights, dtype=torch.float32)
        self._cached_deg_key = cache_key
        self._cached_deg_weights = weights_tensor
        return weights_tensor

    def _sample_candidate(
        self,
        candidates: list[int],
        strategy: NegativeSamplingStrategy,
        weights_dict: dict[int, int] | None = None,
    ) -> int:
        """Sample a single candidate entity ID using the isolated generator."""
        n_candidates = len(candidates)
        if n_candidates == 0:
            raise ValueError("Cannot sample from an empty candidate universe.")

        if strategy == NegativeSamplingStrategy.UNIFORM or weights_dict is None:
            idx = torch.randint(
                0, n_candidates, (1,), generator=self._generator
            ).item()
            return candidates[idx]

        weights_tensor = self._get_dst_degree_weights(candidates, weights_dict)
        idx = torch.multinomial(
            weights_tensor, num_samples=1, generator=self._generator
        ).item()
        return candidates[idx]

    @staticmethod
    def _parse_pos_triples(
        pos_triples: list[tuple[int, int, int]] | torch.Tensor,
    ) -> list[tuple[int, int, int]]:
        """Validate and normalize positive (u, s, d) triples without per-element device sync."""
        if isinstance(pos_triples, torch.Tensor):
            if pos_triples.dtype not in (
                torch.int64,
                torch.int32,
                torch.int16,
                torch.int8,
                torch.uint8,
            ):
                raise TypeError(
                    f"pos_triples must be an integer tensor; received dtype {pos_triples.dtype}"
                )
            if pos_triples.dim() != 2 or pos_triples.size(1) != 3:
                raise ValueError(
                    f"pos_triples tensor must have shape [B, 3]; "
                    f"received shape {list(pos_triples.shape)}"
                )
            if pos_triples.size(0) == 0:
                return []
            pos_cpu = pos_triples.detach().cpu()
            if (pos_cpu < 0).any():
                raise ValueError("pos_triples contains negative entity IDs")
            return [(row[0], row[1], row[2]) for row in pos_cpu.tolist()]

        if isinstance(pos_triples, list):
            if not pos_triples:
                return []
            parsed: list[tuple[int, int, int]] = []
            append = parsed.append
            for item in pos_triples:
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    u, s, d = item[0], item[1], item[2]
                    if (
                        type(u) is int
                        and type(s) is int
                        and type(d) is int
                        and u >= 0
                        and s >= 0
                        and d >= 0
                    ):
                        append((u, s, d))
                        continue
                    if all(isinstance(x, int) and not isinstance(x, bool) for x in item):
                        ui, si, di = int(u), int(s), int(d)
                        if ui < 0 or si < 0 or di < 0:
                            raise ValueError(
                                f"Negative entity ID in positive triple: ({ui}, {si}, {di})"
                            )
                        append((ui, si, di))
                        continue
                raise TypeError(
                    f"Each positive triple must be a 3-tuple of integers; got {item}"
                )
            return parsed

        raise TypeError(
            f"pos_triples must be a torch.Tensor or list[tuple[int, int, int]]; "
            f"got {type(pos_triples).__name__}"
        )

    @staticmethod
    def _empty_negative_batch(
        strategy: NegativeSamplingStrategy,
        num_negatives: int,
    ) -> NegativeBatch:
        """Construct an empty NegativeBatch with canonical CPU long tensor shapes."""
        if num_negatives == 1:
            empty_neg = torch.empty((0, 3), dtype=torch.long)
        elif num_negatives <= 0:
            empty_neg = torch.empty((0, 0), dtype=torch.long)
        else:
            empty_neg = torch.empty((0, num_negatives, 3), dtype=torch.long)
        return NegativeBatch(
            pos_triples=torch.empty((0, 3), dtype=torch.long),
            neg_triples=empty_neg,
            strategy=strategy,
            num_negatives=num_negatives,
            corruption_modes=[],
            pos_indices=torch.empty(0, dtype=torch.long),
        )

    def _get_fast_hist_lookup(
        self,
    ) -> tuple[bool, bool, Any, int]:
        """Return direct hash-table lookup bindings for unmodified TemporalGraphTracker."""
        tracker = self.tracker
        if (
            isinstance(tracker, TemporalGraphTracker)
            and type(tracker).is_historical_triple is TemporalGraphTracker.is_historical_triple
        ):
            hist = tracker._triple_history
            return True, bool(tracker.compact_mode), hist.get, len(hist)
        return False, False, None, 1

    def sample_negatives_for_batch(
        self,
        pos_triples: list[tuple[int, int, int]] | torch.Tensor,
        query_time: float,
        strategy: NegativeSamplingStrategy = NegativeSamplingStrategy.UNIFORM,
        num_negatives: int = 1,
        corrupt_entity: str | CorruptionMode = CorruptionMode.DST_HOST,
        mixed_branches: tuple[str | CorruptionMode, str | CorruptionMode] = (
            CorruptionMode.DST_HOST,
            CorruptionMode.SRC_HOST,
        ),
    ) -> NegativeBatch:
        """Sample unsupervised unobserved negatives for a batch of positive authentication events.

        Args:
            pos_triples: Tensor of shape [B, 3] or list of (u, s, d) integer tuples.
            query_time: Evaluation/scoring timestamp. Only committed history < t is queried.
            strategy: NegativeSamplingStrategy.UNIFORM or NegativeSamplingStrategy.DEGREE_AWARE.
            num_negatives: Number of negative samples per accepted positive event (default 1).
            corrupt_entity: CorruptionMode or string ("dst_host", "src_host", "user", "mixed").
            mixed_branches: Tuple specifying the two corruption modes selected by Bernoulli(0.5)
                when corrupt_entity is "mixed" (default ("dst_host", "src_host")).

        Returns:
            NegativeBatch containing accepted positive triples and corresponding negative triples.
        """
        valid_t = validate_finite_timestamp(query_time)

        if isinstance(strategy, str):
            strategy = NegativeSamplingStrategy(strategy)

        if isinstance(corrupt_entity, str):
            corrupt_entity = CorruptionMode(corrupt_entity)

        parsed_triples = self._parse_pos_triples(pos_triples)
        if not parsed_triples:
            return self._empty_negative_batch(strategy, num_negatives)

        branch_a = (
            CorruptionMode(mixed_branches[0])
            if isinstance(mixed_branches[0], str)
            else mixed_branches[0]
        )
        branch_b = (
            CorruptionMode(mixed_branches[1])
            if isinstance(mixed_branches[1], str)
            else mixed_branches[1]
        )
        for mode_cand in (branch_a, branch_b):
            if mode_cand not in (
                CorruptionMode.DST_HOST,
                CorruptionMode.SRC_HOST,
                CorruptionMode.USER,
            ):
                raise ValueError(f"Unsupported corruption mode: {mode_cand}")

        (
            users_list,
            users_set,
            dst_hosts_list,
            dst_hosts_set,
            src_hosts_list,
            src_hosts_set,
            r3_in_degrees,
        ) = self._get_active_entity_universes(valid_t)

        if self.rng_backend == BATCHED_NEG_BACKEND:
            return self._sample_negatives_batched(
                parsed_triples=parsed_triples,
                valid_t=valid_t,
                strategy=strategy,
                num_negatives=num_negatives,
                corrupt_entity=corrupt_entity,
                branch_a=branch_a,
                branch_b=branch_b,
                users_list=users_list,
                users_set=users_set,
                dst_hosts_list=dst_hosts_list,
                dst_hosts_set=dst_hosts_set,
                src_hosts_list=src_hosts_list,
                src_hosts_set=src_hosts_set,
                r3_in_degrees=r3_in_degrees,
            )

        return self._sample_negatives_legacy(
            parsed_triples=parsed_triples,
            valid_t=valid_t,
            strategy=strategy,
            num_negatives=num_negatives,
            corrupt_entity=corrupt_entity,
            branch_a=branch_a,
            branch_b=branch_b,
            users_list=users_list,
            users_set=users_set,
            dst_hosts_list=dst_hosts_list,
            dst_hosts_set=dst_hosts_set,
            src_hosts_list=src_hosts_list,
            src_hosts_set=src_hosts_set,
            r3_in_degrees=r3_in_degrees,
        )

    def _sample_negatives_legacy(
        self,
        *,
        parsed_triples: list[tuple[int, int, int]],
        valid_t: float,
        strategy: NegativeSamplingStrategy,
        num_negatives: int,
        corrupt_entity: CorruptionMode,
        branch_a: CorruptionMode,
        branch_b: CorruptionMode,
        users_list: list[int],
        users_set: set[int],
        dst_hosts_list: list[int],
        dst_hosts_set: set[int],
        src_hosts_list: list[int],
        src_hosts_set: set[int],
        r3_in_degrees: dict[int, int],
    ) -> NegativeBatch:
        """Tier 1 exact legacy-compatible negative sampling preserving scalar RNG sequence."""
        gen = self._generator
        randint = torch.randint
        multinomial = torch.multinomial
        metrics = self.metrics
        max_retries = self.max_collision_retries
        is_mixed = corrupt_entity == CorruptionMode.MIXED
        is_deg_aware = strategy == NegativeSamplingStrategy.DEGREE_AWARE
        n_dst = len(dst_hosts_list)
        n_src = len(src_hosts_list)
        n_users = len(users_list)
        dst_weights_tensor: torch.Tensor | None = None

        fast_hist, compact_mode, hist_get, hist_len = self._get_fast_hist_lookup()
        tracker_hist_fn = self.tracker.is_historical_triple
        node_limit = _TRIPLE_NODE_LIMIT
        no_hist = fast_hist and hist_len == 0

        if num_negatives <= 0:
            accepted_pos: list[tuple[int, int, int]] = []
            accepted_modes: list[str] = []
            accepted_indices: list[int] = []
            for event_idx, (u, s, d) in enumerate(parsed_triples):
                if is_mixed:
                    draw = randint(0, 2, (1,), generator=gen).item()
                    mode = branch_a if draw == 0 else branch_b
                else:
                    mode = corrupt_entity
                if mode == CorruptionMode.DST_HOST:
                    metrics.attempted_dst_corruptions += 1
                    if u not in users_set:
                        metrics.skipped_cold_start_dst_due_to_user += 1
                        continue
                    if (s not in src_hosts_set and s not in dst_hosts_set) or n_dst == 0:
                        metrics.skipped_cold_start_dst_due_to_src_host += 1
                        continue
                    metrics.accepted_dst_corruptions += 1
                elif mode == CorruptionMode.SRC_HOST:
                    metrics.attempted_src_corruptions += 1
                    if u not in users_set:
                        metrics.skipped_cold_start_src_due_to_user += 1
                        continue
                    if (d not in dst_hosts_set and d not in src_hosts_set) or n_src == 0:
                        metrics.skipped_cold_start_src_due_to_dst_host += 1
                        continue
                    metrics.accepted_src_corruptions += 1
                else:
                    metrics.attempted_user_corruptions += 1
                    if s not in src_hosts_set and s not in dst_hosts_set:
                        metrics.skipped_cold_start_user_due_to_src_host += 1
                        continue
                    if (d not in dst_hosts_set and d not in src_hosts_set) or n_users == 0:
                        metrics.skipped_cold_start_user_due_to_dst_host += 1
                        continue
                    metrics.accepted_user_corruptions += 1
                accepted_pos.append((u, s, d))
                accepted_modes.append(mode.value)
                accepted_indices.append(event_idx)
            pos_t = (
                torch.tensor(accepted_pos, dtype=torch.long)
                if accepted_pos
                else torch.empty((0, 3), dtype=torch.long)
            )
            idx_t = (
                torch.tensor(accepted_indices, dtype=torch.long)
                if accepted_indices
                else torch.empty(0, dtype=torch.long)
            )
            return NegativeBatch(
                pos_triples=pos_t,
                neg_triples=torch.empty((len(accepted_pos), 0), dtype=torch.long),
                strategy=strategy,
                num_negatives=num_negatives,
                corruption_modes=accepted_modes,
                pos_indices=idx_t,
            )

        pos_flat: list[int] = []
        neg_flat: list[int] = []
        accepted_indices: list[int] = []
        accepted_modes_list: list[str] = []
        pos_extend = pos_flat.extend
        neg_extend = neg_flat.extend
        idx_append = accepted_indices.append
        modes_append = accepted_modes_list.append
        out_i = 0

        local_retries = 0
        local_exhausted = 0
        local_att_dst = 0
        local_att_src = 0
        local_att_usr = 0
        local_acc_dst = 0
        local_acc_src = 0
        local_acc_usr = 0
        single_neg = num_negatives == 1

        mode_dst = CorruptionMode.DST_HOST
        mode_src = CorruptionMode.SRC_HOST
        mode_usr = CorruptionMode.USER
        mode_val_dst = "dst_host"
        mode_val_src = "src_host"
        mode_val_usr = "user"
        fixed_mode = corrupt_entity

        for event_idx, (u, s, d) in enumerate(parsed_triples):
            if is_mixed:
                draw = randint(0, 2, (1,), generator=gen).item()
                mode = branch_a if draw == 0 else branch_b
            else:
                mode = fixed_mode

            if mode is mode_dst:
                local_att_dst += 1
                if u not in users_set:
                    metrics.skipped_cold_start_dst_due_to_user += 1
                    continue
                if s not in src_hosts_set and s not in dst_hosts_set:
                    metrics.skipped_cold_start_dst_due_to_src_host += 1
                    continue
                if n_dst == 0:
                    metrics.skipped_cold_start_dst_due_to_src_host += 1
                    continue

                if is_deg_aware and dst_weights_tensor is None:
                    dst_weights_tensor = self._get_dst_degree_weights(
                        dst_hosts_list, r3_in_degrees
                    )

                us_packed_ok = fast_hist and compact_mode and u < node_limit and s < node_limit
                us_prefix = ((u << 40) | (s << 20)) if us_packed_ok else 0

                if single_neg:
                    sampled_val = -1
                    for _retry in range(max_retries):
                        if is_deg_aware:
                            cidx = multinomial(dst_weights_tensor, 1, generator=gen).item()
                        else:
                            cidx = randint(0, n_dst, (1,), generator=gen).item()
                        cand_d = dst_hosts_list[cidx]
                        if cand_d == d:
                            local_retries += 1
                            continue
                        if not no_hist:
                            if fast_hist:
                                hkey = (
                                    (us_prefix | cand_d)
                                    if (us_packed_ok and cand_d < node_limit)
                                    else (u, s, cand_d)
                                )
                                lt = hist_get(hkey)
                                if lt is not None and lt < valid_t:
                                    local_retries += 1
                                    continue
                            elif tracker_hist_fn(u, s, cand_d, valid_t):
                                local_retries += 1
                                continue
                        sampled_val = cand_d
                        break
                    if sampled_val < 0:
                        local_exhausted += 1
                        continue
                    pos_extend((u, s, d))
                    neg_extend((u, s, sampled_val))
                else:
                    chosen_vals: list[int] = []
                    event_failed = False
                    for _neg_k in range(num_negatives):
                        sampled_val = -1
                        for _retry in range(max_retries):
                            if is_deg_aware:
                                cidx = multinomial(dst_weights_tensor, 1, generator=gen).item()
                            else:
                                cidx = randint(0, n_dst, (1,), generator=gen).item()
                            cand_d = dst_hosts_list[cidx]
                            if cand_d == d or cand_d in chosen_vals:
                                local_retries += 1
                                continue
                            if not no_hist:
                                if fast_hist:
                                    hkey = (
                                        (us_prefix | cand_d)
                                        if (us_packed_ok and cand_d < node_limit)
                                        else (u, s, cand_d)
                                    )
                                    lt = hist_get(hkey)
                                    if lt is not None and lt < valid_t:
                                        local_retries += 1
                                        continue
                                elif tracker_hist_fn(u, s, cand_d, valid_t):
                                    local_retries += 1
                                    continue
                            sampled_val = cand_d
                            break
                        if sampled_val < 0:
                            local_exhausted += 1
                            event_failed = True
                            break
                        chosen_vals.append(sampled_val)
                    if event_failed:
                        continue
                    pos_extend((u, s, d))
                    for cv in chosen_vals:
                        neg_extend((u, s, cv))
                local_acc_dst += 1
                modes_append(mode_val_dst)

            elif mode is mode_src:
                local_att_src += 1
                if u not in users_set:
                    metrics.skipped_cold_start_src_due_to_user += 1
                    continue
                if d not in dst_hosts_set and d not in src_hosts_set:
                    metrics.skipped_cold_start_src_due_to_dst_host += 1
                    continue
                if n_src == 0:
                    metrics.skipped_cold_start_src_due_to_dst_host += 1
                    continue

                ud_packed_ok = fast_hist and compact_mode and u < node_limit and d < node_limit
                u_shift = (u << 40) if ud_packed_ok else 0

                if single_neg:
                    sampled_val = -1
                    for _retry in range(max_retries):
                        cidx = randint(0, n_src, (1,), generator=gen).item()
                        cand_s = src_hosts_list[cidx]
                        if cand_s == s:
                            local_retries += 1
                            continue
                        if not no_hist:
                            if fast_hist:
                                hkey = (
                                    (u_shift | (cand_s << 20) | d)
                                    if (ud_packed_ok and cand_s < node_limit)
                                    else (u, cand_s, d)
                                )
                                lt = hist_get(hkey)
                                if lt is not None and lt < valid_t:
                                    local_retries += 1
                                    continue
                            elif tracker_hist_fn(u, cand_s, d, valid_t):
                                local_retries += 1
                                continue
                        sampled_val = cand_s
                        break
                    if sampled_val < 0:
                        local_exhausted += 1
                        continue
                    pos_extend((u, s, d))
                    neg_extend((u, sampled_val, d))
                else:
                    chosen_vals = []
                    event_failed = False
                    for _neg_k in range(num_negatives):
                        sampled_val = -1
                        for _retry in range(max_retries):
                            cidx = randint(0, n_src, (1,), generator=gen).item()
                            cand_s = src_hosts_list[cidx]
                            if cand_s == s or cand_s in chosen_vals:
                                local_retries += 1
                                continue
                            if not no_hist:
                                if fast_hist:
                                    hkey = (
                                        (u_shift | (cand_s << 20) | d)
                                        if (ud_packed_ok and cand_s < node_limit)
                                        else (u, cand_s, d)
                                    )
                                    lt = hist_get(hkey)
                                    if lt is not None and lt < valid_t:
                                        local_retries += 1
                                        continue
                                elif tracker_hist_fn(u, cand_s, d, valid_t):
                                    local_retries += 1
                                    continue
                            sampled_val = cand_s
                            break
                        if sampled_val < 0:
                            local_exhausted += 1
                            event_failed = True
                            break
                        chosen_vals.append(sampled_val)
                    if event_failed:
                        continue
                    pos_extend((u, s, d))
                    for cv in chosen_vals:
                        neg_extend((u, cv, d))
                local_acc_src += 1
                modes_append(mode_val_src)

            elif mode is mode_usr:
                local_att_usr += 1
                if s not in src_hosts_set and s not in dst_hosts_set:
                    metrics.skipped_cold_start_user_due_to_src_host += 1
                    continue
                if d not in dst_hosts_set and d not in src_hosts_set:
                    metrics.skipped_cold_start_user_due_to_dst_host += 1
                    continue
                if n_users == 0:
                    metrics.skipped_cold_start_user_due_to_dst_host += 1
                    continue

                sd_packed_ok = fast_hist and compact_mode and s < node_limit and d < node_limit
                sd_suffix = ((s << 20) | d) if sd_packed_ok else 0

                if single_neg:
                    sampled_val = -1
                    for _retry in range(max_retries):
                        cidx = randint(0, n_users, (1,), generator=gen).item()
                        cand_u = users_list[cidx]
                        if cand_u == u:
                            local_retries += 1
                            continue
                        if not no_hist:
                            if fast_hist:
                                hkey = (
                                    ((cand_u << 40) | sd_suffix)
                                    if (sd_packed_ok and cand_u < node_limit)
                                    else (cand_u, s, d)
                                )
                                lt = hist_get(hkey)
                                if lt is not None and lt < valid_t:
                                    local_retries += 1
                                    continue
                            elif tracker_hist_fn(cand_u, s, d, valid_t):
                                local_retries += 1
                                continue
                        sampled_val = cand_u
                        break
                    if sampled_val < 0:
                        local_exhausted += 1
                        continue
                    pos_extend((u, s, d))
                    neg_extend((sampled_val, s, d))
                else:
                    chosen_vals = []
                    event_failed = False
                    for _neg_k in range(num_negatives):
                        sampled_val = -1
                        for _retry in range(max_retries):
                            cidx = randint(0, n_users, (1,), generator=gen).item()
                            cand_u = users_list[cidx]
                            if cand_u == u or cand_u in chosen_vals:
                                local_retries += 1
                                continue
                            if not no_hist:
                                if fast_hist:
                                    hkey = (
                                        ((cand_u << 40) | sd_suffix)
                                        if (sd_packed_ok and cand_u < node_limit)
                                        else (cand_u, s, d)
                                    )
                                    lt = hist_get(hkey)
                                    if lt is not None and lt < valid_t:
                                        local_retries += 1
                                        continue
                                elif tracker_hist_fn(cand_u, s, d, valid_t):
                                    local_retries += 1
                                    continue
                            sampled_val = cand_u
                            break
                        if sampled_val < 0:
                            local_exhausted += 1
                            event_failed = True
                            break
                        chosen_vals.append(sampled_val)
                    if event_failed:
                        continue
                    pos_extend((u, s, d))
                    for cv in chosen_vals:
                        neg_extend((cv, s, d))
                local_acc_usr += 1
                modes_append(mode_val_usr)

            idx_append(event_idx)
            out_i += 1

        metrics.attempted_dst_corruptions += local_att_dst
        metrics.attempted_src_corruptions += local_att_src
        metrics.attempted_user_corruptions += local_att_usr
        metrics.accepted_dst_corruptions += local_acc_dst
        metrics.accepted_src_corruptions += local_acc_src
        metrics.accepted_user_corruptions += local_acc_usr
        metrics.triple_collision_retries += local_retries
        metrics.exhaustion_dropped_negatives += local_exhausted

        total_gen = out_i * num_negatives
        if is_deg_aware:
            metrics.degree_aware_negatives_generated += total_gen
        else:
            metrics.uniform_negatives_generated += total_gen

        if out_i == 0:
            return self._empty_negative_batch(strategy, num_negatives)

        pos_tensor = torch.tensor(pos_flat, dtype=torch.long).view(out_i, 3)
        neg_shape = (out_i, 3) if single_neg else (out_i, num_negatives, 3)
        neg_tensor = torch.tensor(neg_flat, dtype=torch.long).view(*neg_shape)
        idx_tensor = torch.tensor(accepted_indices, dtype=torch.long)

        return NegativeBatch(
            pos_triples=pos_tensor,
            neg_triples=neg_tensor,
            strategy=strategy,
            num_negatives=num_negatives,
            corruption_modes=accepted_modes_list,
            pos_indices=idx_tensor,
        )

    def _sample_mode_group_batched(
        self,
        *,
        group_events: list[tuple[int, int, int, int]],
        mode: CorruptionMode,
        valid_t: float,
        num_negatives: int,
        use_degree_weights: bool,
        cands_list: list[int],
        weights_tensor: torch.Tensor | None,
    ) -> tuple[list[tuple[int, int, int, int]], list[int], int, int]:
        """O(M * K) batched sampling for one mode without O(|V|) candidate copies."""
        m = len(group_events)
        k = num_negatives
        gen = self._generator
        n_cands = len(cands_list)

        if k <= 0:
            return group_events, [], 0, 0

        max_retries = self.max_collision_retries
        if max_retries <= 0 or n_cands == 0:
            return [], [], 0, m

        coord_idx = (
            2
            if mode == CorruptionMode.DST_HOST
            else (1 if mode == CorruptionMode.SRC_HOST else 0)
        )
        chosen_flat = [0] * (m * k)
        valid_flat = [False] * (m * k)
        row_seen: list[list[int]] = [[] for _ in range(m)] if k > 1 else []

        fast_hist, compact_mode, hist_get, hist_len = self._get_fast_hist_lookup()
        tracker_hist_fn = self.tracker.is_historical_triple
        no_hist = fast_hist and hist_len == 0
        node_limit = _TRIPLE_NODE_LIMIT

        prefixes: list[int] | None = None
        packed_flags: list[bool] = []
        if not no_hist and fast_hist and compact_mode:
            prefixes = []
            if coord_idx == 2:
                for _, u, s, _ in group_events:
                    ok = u < node_limit and s < node_limit
                    packed_flags.append(ok)
                    prefixes.append(((u << 40) | (s << 20)) if ok else 0)
            elif coord_idx == 1:
                for _, u, _, d in group_events:
                    ok = u < node_limit and d < node_limit
                    packed_flags.append(ok)
                    prefixes.append(((u << 40) | d) if ok else 0)
            else:
                for _, _, s, d in group_events:
                    ok = s < node_limit and d < node_limit
                    packed_flags.append(ok)
                    prefixes.append(((s << 20) | d) if ok else 0)

        total_retries = 0
        # Round 0 draws all M*K indices in a single generator call and indexes in O(M*K)
        if use_degree_weights and weights_tensor is not None:
            draws_0 = torch.multinomial(
                weights_tensor, m * k, replacement=True, generator=gen
            ).tolist()
        else:
            draws_0 = torch.randint(0, n_cands, (m * k,), generator=gen).tolist()

        pending_slots: list[int] = []
        pending_append = pending_slots.append
        flat_pos = 0
        for r, (_, u_i, s_i, d_i) in enumerate(group_events):
            orig_v = d_i if coord_idx == 2 else (s_i if coord_idx == 1 else u_i)
            seen_r = row_seen[r] if k > 1 else None
            pref_r = prefixes[r] if (prefixes is not None and packed_flags[r]) else -1
            for _c in range(k):
                cand_v = cands_list[draws_0[flat_pos]]
                chosen_flat[flat_pos] = cand_v
                if cand_v == orig_v:
                    total_retries += 1
                    pending_append(flat_pos)
                    flat_pos += 1
                    continue
                if not no_hist:
                    if fast_hist:
                        if pref_r >= 0 and cand_v < node_limit:
                            if coord_idx == 2:
                                hkey: int | tuple[int, int, int] = pref_r | cand_v
                            elif coord_idx == 1:
                                hkey = pref_r | (cand_v << 20)
                            else:
                                hkey = (cand_v << 40) | pref_r
                        else:
                            if coord_idx == 2:
                                hkey = (u_i, s_i, cand_v)
                            elif coord_idx == 1:
                                hkey = (u_i, cand_v, d_i)
                            else:
                                hkey = (cand_v, s_i, d_i)
                        lt = hist_get(hkey)
                        if lt is not None and lt < valid_t:
                            total_retries += 1
                            pending_append(flat_pos)
                            flat_pos += 1
                            continue
                    else:
                        if coord_idx == 2:
                            is_h = tracker_hist_fn(u_i, s_i, cand_v, valid_t)
                        elif coord_idx == 1:
                            is_h = tracker_hist_fn(u_i, cand_v, d_i, valid_t)
                        else:
                            is_h = tracker_hist_fn(cand_v, s_i, d_i, valid_t)
                        if is_h:
                            total_retries += 1
                            pending_append(flat_pos)
                            flat_pos += 1
                            continue
                if seen_r is not None:
                    if cand_v in seen_r:
                        total_retries += 1
                        pending_append(flat_pos)
                        flat_pos += 1
                        continue
                    seen_r.append(cand_v)
                valid_flat[flat_pos] = True
                flat_pos += 1

        for _retry in range(1, max_retries):
            n_need = len(pending_slots)
            if n_need == 0:
                break
            if use_degree_weights and weights_tensor is not None:
                draws_r = torch.multinomial(
                    weights_tensor, n_need, replacement=True, generator=gen
                ).tolist()
            else:
                draws_r = torch.randint(0, n_cands, (n_need,), generator=gen).tolist()

            next_pending: list[int] = []
            for idx_pos, draw_idx in zip(pending_slots, draws_r, strict=True):
                r = idx_pos // k
                _, u_i, s_i, d_i = group_events[r]
                orig_v = d_i if coord_idx == 2 else (s_i if coord_idx == 1 else u_i)
                cand_v = cands_list[draw_idx]
                chosen_flat[idx_pos] = cand_v
                if cand_v == orig_v:
                    total_retries += 1
                    next_pending.append(idx_pos)
                    continue
                if not no_hist:
                    if fast_hist:
                        pref_r = prefixes[r] if (prefixes is not None and packed_flags[r]) else -1
                        if pref_r >= 0 and cand_v < node_limit:
                            if coord_idx == 2:
                                hkey = pref_r | cand_v
                            elif coord_idx == 1:
                                hkey = pref_r | (cand_v << 20)
                            else:
                                hkey = (cand_v << 40) | pref_r
                        else:
                            if coord_idx == 2:
                                hkey = (u_i, s_i, cand_v)
                            elif coord_idx == 1:
                                hkey = (u_i, cand_v, d_i)
                            else:
                                hkey = (cand_v, s_i, d_i)
                        lt = hist_get(hkey)
                        if lt is not None and lt < valid_t:
                            total_retries += 1
                            next_pending.append(idx_pos)
                            continue
                    else:
                        if coord_idx == 2:
                            is_h = tracker_hist_fn(u_i, s_i, cand_v, valid_t)
                        elif coord_idx == 1:
                            is_h = tracker_hist_fn(u_i, cand_v, d_i, valid_t)
                        else:
                            is_h = tracker_hist_fn(cand_v, s_i, d_i, valid_t)
                        if is_h:
                            total_retries += 1
                            next_pending.append(idx_pos)
                            continue
                if k > 1:
                    seen_r = row_seen[r]
                    if cand_v in seen_r:
                        total_retries += 1
                        next_pending.append(idx_pos)
                        continue
                    seen_r.append(cand_v)
                valid_flat[idx_pos] = True
            pending_slots = next_pending

        if not pending_slots:
            return group_events, chosen_flat, total_retries, 0

        failed_rows = {slot // k for slot in pending_slots}
        ok_events: list[tuple[int, int, int, int]] = []
        ok_chosen: list[int] = []
        for r, ev in enumerate(group_events):
            if r in failed_rows:
                continue
            ok_events.append(ev)
            base = r * k
            ok_chosen.extend(chosen_flat[base : base + k])
        return ok_events, ok_chosen, total_retries, len(failed_rows)

    def _sample_negatives_batched(
        self,
        *,
        parsed_triples: list[tuple[int, int, int]],
        valid_t: float,
        strategy: NegativeSamplingStrategy,
        num_negatives: int,
        corrupt_entity: CorruptionMode,
        branch_a: CorruptionMode,
        branch_b: CorruptionMode,
        users_list: list[int],
        users_set: set[int],
        dst_hosts_list: list[int],
        dst_hosts_set: set[int],
        src_hosts_list: list[int],
        src_hosts_set: set[int],
        r3_in_degrees: dict[int, int],
    ) -> NegativeBatch:
        """Tier 2 batched_neg_v1 implementation using batched torch RNG draws per batch."""
        n_events = len(parsed_triples)
        metrics = self.metrics
        is_mixed = corrupt_entity == CorruptionMode.MIXED
        is_deg_aware = strategy == NegativeSamplingStrategy.DEGREE_AWARE
        n_dst = len(dst_hosts_list)
        n_src = len(src_hosts_list)
        n_users = len(users_list)

        mixed_draws: list[int] | None = (
            torch.randint(0, 2, (n_events,), generator=self._generator).tolist()
            if is_mixed
            else None
        )

        dst_events: list[tuple[int, int, int, int]] = []
        src_events: list[tuple[int, int, int, int]] = []
        usr_events: list[tuple[int, int, int, int]] = []
        mode_dst = CorruptionMode.DST_HOST
        mode_src = CorruptionMode.SRC_HOST
        mode_usr = CorruptionMode.USER
        fixed_mode = corrupt_entity

        for event_idx, (u, s, d) in enumerate(parsed_triples):
            mode = (
                (branch_a if mixed_draws[event_idx] == 0 else branch_b)
                if mixed_draws is not None
                else fixed_mode
            )
            if mode is mode_dst:
                metrics.attempted_dst_corruptions += 1
                if u not in users_set:
                    metrics.skipped_cold_start_dst_due_to_user += 1
                    continue
                if (s not in src_hosts_set and s not in dst_hosts_set) or n_dst == 0:
                    metrics.skipped_cold_start_dst_due_to_src_host += 1
                    continue
                dst_events.append((event_idx, u, s, d))
            elif mode is mode_src:
                metrics.attempted_src_corruptions += 1
                if u not in users_set:
                    metrics.skipped_cold_start_src_due_to_user += 1
                    continue
                if (d not in dst_hosts_set and d not in src_hosts_set) or n_src == 0:
                    metrics.skipped_cold_start_src_due_to_dst_host += 1
                    continue
                src_events.append((event_idx, u, s, d))
            else:
                metrics.attempted_user_corruptions += 1
                if s not in src_hosts_set and s not in dst_hosts_set:
                    metrics.skipped_cold_start_user_due_to_src_host += 1
                    continue
                if (d not in dst_hosts_set and d not in src_hosts_set) or n_users == 0:
                    metrics.skipped_cold_start_user_due_to_dst_host += 1
                    continue
                usr_events.append((event_idx, u, s, d))

        if not dst_events and not src_events and not usr_events:
            return self._empty_negative_batch(strategy, num_negatives)

        dst_weights_tensor = (
            self._get_dst_degree_weights(dst_hosts_list, r3_in_degrees)
            if (is_deg_aware and dst_events)
            else None
        )

        group_results: list[
            tuple[CorruptionMode, list[tuple[int, int, int, int]], list[int]]
        ] = []
        for mode, events, cands_list, w_tensor, use_deg in (
            (mode_dst, dst_events, dst_hosts_list, dst_weights_tensor, is_deg_aware),
            (mode_src, src_events, src_hosts_list, None, False),
            (mode_usr, usr_events, users_list, None, False),
        ):
            if not events:
                continue
            ok_events, ok_chosen, retries_n, exhausted_n = self._sample_mode_group_batched(
                group_events=events,
                mode=mode,
                valid_t=valid_t,
                num_negatives=num_negatives,
                use_degree_weights=use_deg,
                cands_list=cands_list,
                weights_tensor=w_tensor,
            )
            metrics.triple_collision_retries += retries_n
            metrics.exhaustion_dropped_negatives += exhausted_n
            n_ok = len(ok_events)
            if mode is mode_dst:
                metrics.accepted_dst_corruptions += n_ok
            elif mode is mode_src:
                metrics.accepted_src_corruptions += n_ok
            else:
                metrics.accepted_user_corruptions += n_ok
            if n_ok > 0:
                group_results.append((mode, ok_events, ok_chosen))

        if not group_results:
            return self._empty_negative_batch(strategy, num_negatives)

        k = num_negatives
        pos_flat: list[int] = []
        neg_flat: list[int] = []
        idx_list: list[int] = []
        modes_out: list[str] = []
        pos_extend = pos_flat.extend
        neg_extend = neg_flat.extend

        if len(group_results) == 1:
            mode0, evs0, ch0 = group_results[0]
            total_ok = len(evs0)
            m_val = mode0.value
            modes_out = [m_val] * total_ok
            if k <= 0:
                for ev_idx, u, s, d in evs0:
                    pos_extend((u, s, d))
                    idx_list.append(ev_idx)
            elif mode0 is mode_dst:
                c_pos = 0
                for ev_idx, u, s, d in evs0:
                    pos_extend((u, s, d))
                    idx_list.append(ev_idx)
                    for _ in range(k):
                        neg_extend((u, s, ch0[c_pos]))
                        c_pos += 1
            elif mode0 is mode_src:
                c_pos = 0
                for ev_idx, u, s, d in evs0:
                    pos_extend((u, s, d))
                    idx_list.append(ev_idx)
                    for _ in range(k):
                        neg_extend((u, ch0[c_pos], d))
                        c_pos += 1
            else:
                c_pos = 0
                for ev_idx, u, s, d in evs0:
                    pos_extend((u, s, d))
                    idx_list.append(ev_idx)
                    for _ in range(k):
                        neg_extend((ch0[c_pos], s, d))
                        c_pos += 1
        else:
            combined: list[tuple[int, int, int, int, str, list[int]]] = []
            for mode_g, evs_g, ch_g in group_results:
                m_val = mode_g.value
                c_pos = 0
                for ev_idx, u, s, d in evs_g:
                    sl = ch_g[c_pos : c_pos + k] if k > 0 else []
                    c_pos += k
                    combined.append((ev_idx, u, s, d, m_val, sl))
            combined.sort(key=lambda item: item[0])
            total_ok = len(combined)
            for ev_idx, u, s, d, m_val, sl in combined:
                pos_extend((u, s, d))
                idx_list.append(ev_idx)
                modes_out.append(m_val)
                if k > 0:
                    if m_val == "dst_host":
                        for cv in sl:
                            neg_extend((u, s, cv))
                    elif m_val == "src_host":
                        for cv in sl:
                            neg_extend((u, cv, d))
                    else:
                        for cv in sl:
                            neg_extend((cv, s, d))

        total_gen = max(0, k) * total_ok
        if is_deg_aware:
            metrics.degree_aware_negatives_generated += total_gen
        else:
            metrics.uniform_negatives_generated += total_gen

        pos_tensor = torch.tensor(pos_flat, dtype=torch.long).view(total_ok, 3)
        idx_tensor = torch.tensor(idx_list, dtype=torch.long)
        if k == 1:
            neg_tensor = torch.tensor(neg_flat, dtype=torch.long).view(total_ok, 3)
        elif k <= 0:
            neg_tensor = torch.empty((total_ok, 0), dtype=torch.long)
        else:
            neg_tensor = torch.tensor(neg_flat, dtype=torch.long).view(total_ok, k, 3)

        return NegativeBatch(
            pos_triples=pos_tensor,
            neg_triples=neg_tensor,
            strategy=strategy,
            num_negatives=num_negatives,
            corruption_modes=modes_out,
            pos_indices=idx_tensor,
        )
