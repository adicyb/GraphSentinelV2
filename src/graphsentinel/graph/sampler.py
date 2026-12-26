"""Temporal heterogeneous neighborhood sampling for causal GNN message passing.

Implements Step 3.2.3 under Architectural Decision A10:
- Deterministic, causally correct temporal neighborhood sampling on USER/HOST graphs.
- Strict causal inequality: edge_timestamp < query_timestamp (t' < t).
- Pure PyTorch implementation without compiled C++ dependencies (resolves O1).
- Per-relation fanout and multi-hop neighborhood expansion.
- Atomic paired-edge retention: (|R1| == |R1_rev|, |R2| == |R2_rev|, |R3| == |R3_rev|).
- Duplicate prevention via canonical logical edge keys:
    R1: ("R1", user, host)
    R2: ("R2", user, host)
    R3: ("R3", src_host, dst_host)
- Hard capacity ceilings (max_nodes, max_edges) with deterministic truncation priority.
- Set-based unique seed node deduplication.
- Isolated torch.Generator preserving global RNG state.
- Full provenance context tracking and strict tamper rejection.
- Zero mutation of source graph tensors or tracker state.
- Strict score-before-update separation: edge attributes preserved for GNN message
  passing, decoupled from event-level scoring context S(e) = f(h_user, h_src_host, h_dst_host).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph._native_csr import NativeCSRWorkspaceHandle, is_native_csr_available
from graphsentinel.graph.builder import SnapshotBundle, SnapshotProvenanceContext
from graphsentinel.graph.rng_state import (
    CPP_CSR_BACKEND,
    SPLITMIX64_ALGORITHM,
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
    derive_deterministic_chunk_seed,
    expected_torch_generator_state_bytes,
    serialize_torch_generator_v14,
    validate_backend_algorithm_pair,
    validate_torch_generator_tensor_state,
    validate_v14_sampler_rng_state,
)
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_TYPES,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.graph.temporal_tracker import validate_finite_timestamp

if TYPE_CHECKING:
    from graphsentinel.graph.temporal_tracker import TemporalGraphTracker

_T = TypeVar("_T")


class SubgraphSizeLimitError(RuntimeError):
    """Raised when a single-event subgraph exceeds the emergency OOM node/edge ceiling."""


class NeighborSamplingStrategy(str, Enum):
    """Sampling strategies for candidate neighbor selection."""

    UNIFORM = "uniform"
    DEGREE_AWARE = "degree_aware"


@dataclass
class NeighborSamplerMetrics:
    """Observability telemetry metrics for temporal neighborhood sampling."""

    subgraph_truncation_event_count: int = 0
    dropped_nodes_count: int = 0
    dropped_edges_count: int = 0
    hop1_sampled_edges: int = 0
    hop2_sampled_edges: int = 0
    subbatch_split_events: int = 0
    neighbors_examined_count: int = 0
    neighbors_selected_count: int = 0
    rejection_fallback_count: int = 0
    preflight_probes_count: int = 0
    rejected_preflight_probes_count: int = 0
    heterodata_materializations_count: int = 0
    feature_gathers_count: int = 0


@dataclass(frozen=True)
class CausalNeighborSubgraph:
    """Localized k-hop message-passing subgraph for a batch of target events."""

    subgraph_data: HeteroData
    seed_node_dict: dict[str, torch.Tensor]
    batch_size: int
    query_time: float
    tracker_instance_id: str
    committed_generation: int
    fanout: list[int]
    seed: int


@dataclass(frozen=True, slots=True)
class TopologyResult:
    """Integer-only k-hop topology buffer prior to feature/tensor materialization."""

    validated_seeds: dict[str, torch.Tensor]
    sampled_nodes: dict[str, set[int] | np.ndarray]
    rel_edges_src: tuple[list[int] | np.ndarray, list[int] | np.ndarray, list[int] | np.ndarray]
    rel_edges_dst: tuple[list[int] | np.ndarray, list[int] | np.ndarray, list[int] | np.ndarray]
    rel_edges_slot: tuple[list[int] | np.ndarray, list[int] | np.ndarray, list[int] | np.ndarray]
    total_edges: int
    total_nodes: int
    batch_size: int
    effective_query_time: float
    effective_seed: int
    aborted_early: bool = False


def _canonical_edge_info(
    rel: tuple[str, str, str],
    src: int,
    dst: int,
) -> tuple[
    tuple[str, int, int],
    tuple[str, str, str],
    tuple[str, str, str],
    tuple[int, int],
    tuple[int, int],
]:
    """Map any directed edge to its canonical logical key and forward/reverse relations.

    Returns:
        (logical_key, fwd_rel, rev_rel, fwd_pair, rev_pair)
    """
    if rel == REL_R1:
        return ("R1", src, dst), REL_R1, REL_R1_REV, (src, dst), (dst, src)
    elif rel == REL_R1_REV:
        return ("R1", dst, src), REL_R1, REL_R1_REV, (dst, src), (src, dst)
    elif rel == REL_R2:
        return ("R2", src, dst), REL_R2, REL_R2_REV, (src, dst), (dst, src)
    elif rel == REL_R2_REV:
        return ("R2", dst, src), REL_R2, REL_R2_REV, (dst, src), (src, dst)
    elif rel == REL_R3:
        return ("R3", src, dst), REL_R3, REL_R3_REV, (src, dst), (dst, src)
    elif rel == REL_R3_REV:
        return ("R3", dst, src), REL_R3, REL_R3_REV, (dst, src), (src, dst)
    else:
        return (f"{rel[1]}", src, dst), rel, rel, (src, dst), (dst, src)


_LOGICAL_REL_PAIRS: tuple[
    tuple[tuple[str, str, str], tuple[str, str, str]], ...
] = (
    (REL_R1, REL_R1_REV),
    (REL_R2, REL_R2_REV),
    (REL_R3, REL_R3_REV),
)

_RELATION_SPECS: dict[
    tuple[str, str, str],
    tuple[int, bool, tuple[str, str, str], tuple[str, str, str]],
] = {
    REL_R1: (0, False, REL_R1, REL_R1_REV),
    REL_R1_REV: (0, True, REL_R1, REL_R1_REV),
    REL_R2: (1, False, REL_R2, REL_R2_REV),
    REL_R2_REV: (1, True, REL_R2, REL_R2_REV),
    REL_R3: (2, False, REL_R3, REL_R3_REV),
    REL_R3_REV: (2, True, REL_R3, REL_R3_REV),
}


class _LazySplitMix64:
    """SplitMix64 PRNG lazily seeded from a PyTorch Generator on first draw.

    If a sampling step requires zero random draws (e.g. under-fanout nodes),
    the underlying torch.Generator stays untouched, preserving exact RNG state
    parity with legacy paths.
    """

    __slots__ = ("_gen", "_state", "_initialized")

    def __init__(self, gen: torch.Generator) -> None:
        self._gen = gen
        self._state: int = 0
        self._initialized: bool = False

    def _next_u64(self) -> int:
        if not self._initialized:
            seed_val = int(
                torch.randint(
                    0,
                    1 << 62,
                    (1,),
                    generator=self._gen,
                    dtype=torch.int64,
                ).item()
            )
            self._state = (seed_val ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            self._initialized = True
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_int(self, span: int) -> int:
        """Return a uniform unbiased integer in [0, span)."""
        if span <= 1:
            return 0
        bit_len = (span - 1).bit_length()
        mask = (1 << bit_len) - 1
        shift = 64 - bit_len
        while True:
            val = (self._next_u64() >> shift) & mask
            if val < span:
                return val


def _collect_all_eligible_csr(
    u: int,
    is_rev: bool,
    b_nbr: np.ndarray,
    b_slot: np.ndarray,
    d_nbr: list[int],
    d_slot: list[int],
    last_seen_arr: np.ndarray,
    eff_query_time: float,
    visited_set: set[int],
) -> list[tuple[int, int, int, int, int]]:
    """Collect all strictly causal, unvisited logical neighbors across CSR base + delta."""
    eligible: list[tuple[int, int, int, int, int]] = []
    if b_nbr.size:
        b_idx = np.flatnonzero(last_seen_arr[b_slot] < eff_query_time)
        if b_idx.size:
            b_elig_nbr = b_nbr[b_idx].tolist()
            b_elig_slot = b_slot[b_idx].tolist()
            if is_rev:
                for v, slot in zip(b_elig_nbr, b_elig_slot, strict=True):
                    packed_key = (v << 32) | u
                    if packed_key not in visited_set:
                        eligible.append((v, slot, packed_key, v, u))
            else:
                u_shifted = u << 32
                for v, slot in zip(b_elig_nbr, b_elig_slot, strict=True):
                    packed_key = u_shifted | v
                    if packed_key not in visited_set:
                        eligible.append((v, slot, packed_key, u, v))
    if len(d_nbr) > 0:
        d_nbr_list = d_nbr.tolist() if isinstance(d_nbr, np.ndarray) else d_nbr
        d_slot_list = d_slot.tolist() if isinstance(d_slot, np.ndarray) else d_slot
        if is_rev:
            for v, slot in zip(d_nbr_list, d_slot_list, strict=True):
                if float(last_seen_arr[slot]) < eff_query_time:
                    packed_key = (v << 32) | u
                    if packed_key not in visited_set:
                        eligible.append((v, slot, packed_key, v, u))
        else:
            u_shifted = u << 32
            for v, slot in zip(d_nbr_list, d_slot_list, strict=True):
                if float(last_seen_arr[slot]) < eff_query_time:
                    packed_key = u_shifted | v
                    if packed_key not in visited_set:
                        eligible.append((v, slot, packed_key, u, v))
    return eligible


def _partial_fisher_yates(
    items: list[tuple[int, int, int, int, int]],
    k: int,
    rng: _LazySplitMix64,
) -> list[tuple[int, int, int, int, int]]:
    """Select `k` elements uniformly without replacement in-place."""
    n = len(items)
    if k >= n:
        return items
    for i in range(k):
        j = i + rng.next_int(n - i)
        if j != i:
            items[i], items[j] = items[j], items[i]
    return items[:k]


def _sample_uniform_csr_neighbors(
    u: int,
    is_rev: bool,
    b_nbr: np.ndarray,
    b_slot: np.ndarray,
    d_nbr: np.ndarray | list[int],
    d_slot: np.ndarray | list[int],
    last_seen_arr: np.ndarray,
    eff_query_time: float,
    visited_set: set[int],
    fanout_k: int,
    rng: _LazySplitMix64,
) -> tuple[list[tuple[int, int, int, int, int]], int, bool]:
    """Conditional O(k) uniform neighbor sampling over CSR base + delta segments.

    Returns:
        (selected_entries, neighbors_examined, used_fallback)
        where each entry is `(v, slot, packed_key, fwd_src, fwd_dst)`.
    """
    base_len = len(b_nbr)
    delta_len = len(d_nbr)
    total_deg = base_len + delta_len
    if total_deg == 0 or fanout_k <= 0:
        return [], 0, False

    if total_deg <= 4 * fanout_k:
        eligible = _collect_all_eligible_csr(
            u, is_rev, b_nbr, b_slot, d_nbr, d_slot,
            last_seen_arr, eff_query_time, visited_set,
        )
        if len(eligible) <= fanout_k:
            if delta_len > 0 and len(eligible) > 1:
                eligible.sort(key=lambda item: item[0])
            return eligible, total_deg, False
        return _partial_fisher_yates(eligible, fanout_k, rng), total_deg, False

    # High-degree conditional O(k) sparse Fisher-Yates / Knuth rejection loop.
    max_trials = min(total_deg, 4 * fanout_k + 32)
    selected: list[tuple[int, int, int, int, int]] = []
    swaps: dict[int, int] = {}
    examined = 0

    for step in range(max_trials):
        span = total_deg - step
        r = step + rng.next_int(span)
        idx = swaps.get(r, r)
        if r != step:
            swaps[r] = swaps.get(step, step)
        examined += 1

        if idx < base_len:
            v = int(b_nbr[idx])
            slot = int(b_slot[idx])
        else:
            d_idx = idx - base_len
            v = int(d_nbr[d_idx])
            slot = int(d_slot[d_idx])

        if float(last_seen_arr[slot]) < eff_query_time:
            if is_rev:
                fwd_src, fwd_dst = v, u
            else:
                fwd_src, fwd_dst = u, v
            packed_key = (fwd_src << 32) | fwd_dst
            if packed_key not in visited_set:
                selected.append((v, slot, packed_key, fwd_src, fwd_dst))
                if len(selected) == fanout_k:
                    return selected, examined, False

    # If max_trials exhausted all total_deg positions without replacement,
    # every eligible neighbor in [0, total_deg) has already been found.
    if max_trials == total_deg:
        if len(selected) > 1:
            selected.sort(key=lambda item: item[0])
        return selected, examined, False

    # Exact uniform fallback preserves binomial-symmetric subset probability 1 / C(E, K).
    eligible = _collect_all_eligible_csr(
        u, is_rev, b_nbr, b_slot, d_nbr, d_slot,
        last_seen_arr, eff_query_time, visited_set,
    )
    examined += total_deg
    if len(eligible) <= fanout_k:
        if len(eligible) > 1:
            eligible.sort(key=lambda item: item[0])
        return eligible, examined, True
    return _partial_fisher_yates(eligible, fanout_k, rng), examined, True


def _select_degree_aware_csr_neighbors(
    u: int,
    is_rev: bool,
    b_nbr: np.ndarray,
    b_slot: np.ndarray,
    d_nbr: np.ndarray | list[int],
    d_slot: np.ndarray | list[int],
    last_seen_arr: np.ndarray,
    count_arr: np.ndarray,
    eff_query_time: float,
    visited_set: set[int],
    fanout_k: int,
    active_gen: torch.Generator,
) -> tuple[list[tuple[int, int, int, int, int]], int]:
    """Recurrence-weighted sampling without replacement over CSR base + delta segments."""
    delta_len = len(d_nbr)
    total_deg = len(b_nbr) + delta_len
    if total_deg == 0 or fanout_k <= 0:
        return [], 0
    eligible = _collect_all_eligible_csr(
        u, is_rev, b_nbr, b_slot, d_nbr, d_slot,
        last_seen_arr, eff_query_time, visited_set,
    )
    if len(eligible) <= fanout_k:
        if delta_len > 0 and len(eligible) > 1:
            eligible.sort(key=lambda item: item[0])
        return eligible, total_deg
    weights = torch.tensor(
        [float(count_arr[c[1]]) + 1.0 for c in eligible],
        dtype=torch.float32,
    )
    sel_idx = torch.multinomial(
        weights,
        fanout_k,
        replacement=False,
        generator=active_gen,
    ).tolist()
    return [eligible[i] for i in sel_idx], total_deg


def _build_gid_lut(sorted_node_ids: np.ndarray) -> np.ndarray | None:
    """Build an O(1) lookup array for non-negative global IDs up to 1,048,576."""
    n = int(sorted_node_ids.shape[0])
    if n == 0:
        return None
    max_gid = int(sorted_node_ids[-1])
    if max_gid <= 1_048_576 and int(sorted_node_ids[0]) >= 0:
        lut = np.empty(max_gid + 1, dtype=np.int64)
        lut[sorted_node_ids] = np.arange(n, dtype=np.int64)
        return lut
    return None


def _remap_ids_vectorized(
    sorted_node_ids: np.ndarray,
    global_ids: np.ndarray,
    lut: np.ndarray | None = None,
) -> np.ndarray:
    """Map sorted unique global node IDs to [0..N-1] local indices without Python dicts."""
    if global_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    if lut is not None:
        return lut[global_ids]
    n = int(sorted_node_ids.shape[0])
    max_gid = int(sorted_node_ids[-1])
    if max_gid <= 1_048_576 and int(sorted_node_ids[0]) >= 0:
        local_lut = np.empty(max_gid + 1, dtype=np.int64)
        local_lut[sorted_node_ids] = np.arange(n, dtype=np.int64)
        return local_lut[global_ids]
    return np.searchsorted(sorted_node_ids, global_ids)


class HeteroNeighborSampler:
    """Deterministic, causally correct neighborhood sampler for heterogeneous USER/HOST graphs."""

    def __init__(
        self,
        fanout: list[int] | None = None,
        num_neighbors: list[int] | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        seed: int = 42,
        strategy: NeighborSamplingStrategy | str = NeighborSamplingStrategy.UNIFORM,
        rng_backend: str = TORCH_LEGACY_BACKEND,
        rng_algorithm: str = TORCH_GENERATOR_ALGORITHM,
        use_native: bool = True,
        omp_min_frontier: int = 64,
    ) -> None:
        """Initialize temporal heterogeneous neighbor sampler.

        Args:
            fanout: List of per-relation expansion fanouts per hop, e.g. [15, 10].
            num_neighbors: Alias for fanout.
            max_nodes: Hard ceiling on unique nodes in sampled subgraph.
            max_edges: Hard ceiling on directed edges in sampled subgraph.
            seed: Deterministic random seed for isolated RNG.
            strategy: Neighbor selection distribution ('uniform' or 'degree_aware').
            rng_backend: Active sampler backend identifier ('torch_legacy' or 'cpp_csr').
            rng_algorithm: Active RNG algorithm identifier ('torch_generator' or 'splitmix64').
            use_native: Enable C++17/OpenMP ctypes CSR acceleration when available.
            omp_min_frontier: Minimum sorted frontier size to engage OpenMP in cpp_csr mode.
        """
        if fanout is not None:
            self.fanout = [int(k) for k in fanout]
        elif num_neighbors is not None:
            self.fanout = [int(k) for k in num_neighbors]
        else:
            self.fanout = [15, 10]

        for k in self.fanout:
            if k < 0:
                raise ValueError(f"Fanout values must be non-negative integers, got {k}")

        self.num_neighbors = list(self.fanout)
        self.max_nodes = int(max_nodes) if max_nodes is not None else None
        if self.max_nodes is not None and self.max_nodes <= 0:
            raise ValueError(f"max_nodes must be positive, got {self.max_nodes}")

        self.max_edges = int(max_edges) if max_edges is not None else None
        if self.max_edges is not None and self.max_edges <= 0:
            raise ValueError(f"max_edges must be positive, got {self.max_edges}")

        self.seed = int(seed)
        if isinstance(strategy, str):
            self.strategy = NeighborSamplingStrategy(strategy.lower())
        else:
            self.strategy = strategy

        self.rng_backend, self.rng_algorithm = validate_backend_algorithm_pair(
            rng_backend, rng_algorithm, require_implemented=True
        )
        self.use_native = bool(use_native)
        self._omp_min_frontier = max(1, int(omp_min_frontier))
        self._native_ws: NativeCSRWorkspaceHandle | None = None

        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(self.seed)
        self._expected_torch_state_len = expected_torch_generator_state_bytes()
        self._cpp_rng_state: int = int(self.seed) & 0xFFFFFFFFFFFFFFFF
        self._cpp_seq_counter: int = 0
        self._explicit_epoch: int | None = None
        self._pass_counter: int = 0
        self._active_chunk_timestamp: float | None = None
        self._active_chunk_index: int = 0
        self._chunk_sequence_counter: int = 0
        self.metrics = NeighborSamplerMetrics()

    @property
    def subgraph_truncation_event_count(self) -> int:
        """Total number of capacity truncation events encountered."""
        return self.metrics.subgraph_truncation_event_count

    def reset_metrics(self) -> None:
        """Reset internal observability telemetry counters."""
        self.metrics = NeighborSamplerMetrics()

    def _next_cpp_probe_seed(self) -> int:
        """Advance isolated SplitMix64 state and return a deterministic 63-bit probe seed."""
        s = (self._cpp_rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._cpp_rng_state = s
        self._cpp_seq_counter += 1
        z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF

    def _get_native_ws(self) -> NativeCSRWorkspaceHandle | None:
        """Lazily initialize reusable C++ workspace when native CSR execution is permitted."""
        if not self.use_native or not is_native_csr_available():
            return None
        if self._native_ws is None:
            self._native_ws = NativeCSRWorkspaceHandle()
        return self._native_ws

    def set_seed(self, seed: int) -> None:
        """Re-seed isolated generator and reset chunk stream cursors."""
        self.seed = int(seed)
        self._generator.manual_seed(self.seed)
        self._cpp_rng_state = int(self.seed) & 0xFFFFFFFFFFFFFFFF
        self._cpp_seq_counter = 0
        self._explicit_epoch = None
        self._pass_counter = 0
        self._active_chunk_timestamp = None
        self._active_chunk_index = 0
        self._chunk_sequence_counter = 0

    def begin_epoch(self, epoch: int) -> None:
        """Start a deterministic epoch stream for per-chunk RNG derivation."""
        self._explicit_epoch = int(epoch)
        self._active_chunk_timestamp = None
        self._active_chunk_index = 0

    def advance_stream_pass(self) -> None:
        """Advance monotonic stream pass counter when starting a standalone epoch stream."""
        self._pass_counter += 1
        self._active_chunk_timestamp = None
        self._active_chunk_index = 0

    def resolve_chunk_index(
        self,
        query_time: float,
        explicit_chunk_index: int | None = None,
    ) -> int:
        """Resolve and advance the monotonic per-timestamp chunk index."""
        valid_q = validate_finite_timestamp(query_time)
        if explicit_chunk_index is not None:
            idx = int(explicit_chunk_index)
            if idx < 0:
                raise ValueError(f"chunk_index must be non-negative, got {idx}.")
            self._active_chunk_timestamp = valid_q
            self._active_chunk_index = idx + 1
            self._chunk_sequence_counter += 1
            return idx

        if self._active_chunk_timestamp == valid_q:
            idx = self._active_chunk_index
            self._active_chunk_index += 1
        else:
            idx = 0
            self._active_chunk_timestamp = valid_q
            self._active_chunk_index = 1
        self._chunk_sequence_counter += 1
        return idx

    def derive_slice_generator(
        self,
        query_time: float,
        chunk_index: int,
        slice_lo: int,
        slice_hi: int,
    ) -> tuple[int, torch.Generator]:
        """Derive a fresh isolated deterministic torch.Generator for a chunk/slice."""
        stream_epoch = (
            self._explicit_epoch if self._explicit_epoch is not None else self._pass_counter
        )
        slice_seed = derive_deterministic_chunk_seed(
            base_seed=self.seed,
            stream_epoch=stream_epoch,
            query_time=query_time,
            chunk_index=chunk_index,
            slice_lo=slice_lo,
            slice_hi=slice_hi,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(slice_seed)
        return slice_seed, gen

    def get_rng_state(self) -> dict[str, Any]:
        """Return structured schema v1.4 RNG state dictionary for checkpoint serialization."""
        extra = {
            "stream_epoch": self._explicit_epoch,
            "pass_counter": self._pass_counter,
            "active_chunk_timestamp": self._active_chunk_timestamp,
            "active_chunk_index": self._active_chunk_index,
            "chunk_sequence_counter": self._chunk_sequence_counter,
        }
        if self.rng_backend == CPP_CSR_BACKEND and self.rng_algorithm == SPLITMIX64_ALGORITHM:
            return {
                "schema_version": "1.4",
                "backend": self.rng_backend,
                "rng_algorithm": self.rng_algorithm,
                "seed": int(self.seed),
                "state": {
                    "splitmix_state": int(self._cpp_rng_state),
                    "sequence_counter": int(self._cpp_seq_counter),
                },
                **extra,
            }
        return serialize_torch_generator_v14(
            self._generator,
            seed=self.seed,
            backend=self.rng_backend,
            rng_algorithm=self.rng_algorithm,
            extra=extra,
        )

    def set_rng_state(self, state: dict[str, Any] | torch.Tensor) -> None:
        """Restore sampler RNG state from v1.4 dict or legacy v1.3 uint8 tensor."""
        if isinstance(state, dict):
            validated = validate_v14_sampler_rng_state(
                state,
                expected_backend=self.rng_backend,
                expected_algorithm=self.rng_algorithm,
                expected_torch_state_len=self._expected_torch_state_len,
            )
            if (
                self.rng_backend == CPP_CSR_BACKEND
                and self.rng_algorithm == SPLITMIX64_ALGORITHM
            ):
                inner_state = validated["state"]
                self._cpp_rng_state = int(inner_state["splitmix_state"])
                self._cpp_seq_counter = int(inner_state["sequence_counter"])
            else:
                self._generator.set_state(validated["state"])
            if validated.get("seed") is not None:
                self.seed = int(validated["seed"])
            self._explicit_epoch = validated.get("stream_epoch", None)
            self._pass_counter = int(validated.get("pass_counter", 0) or 0)
            ts = validated.get("active_chunk_timestamp", None)
            self._active_chunk_timestamp = float(ts) if ts is not None else None
            self._active_chunk_index = int(validated.get("active_chunk_index", 0) or 0)
            self._chunk_sequence_counter = int(
                validated.get("chunk_sequence_counter", 0) or 0
            )
            return

        if isinstance(state, torch.Tensor):
            legacy_tensor = validate_torch_generator_tensor_state(
                state,
                expected_len=self._expected_torch_state_len,
                active_backend=self.rng_backend,
                active_algorithm=self.rng_algorithm,
            )
            self._generator.set_state(legacy_tensor)
            self._explicit_epoch = None
            self._pass_counter = 0
            self._active_chunk_timestamp = None
            self._active_chunk_index = 0
            self._chunk_sequence_counter = 0
            return

        raise ValueError(
            f"Invalid neighbor_sampler_rng_state type {type(state).__name__}: "
            "expected structured v1.4 dict or legacy v1.3 torch.uint8 Tensor."
        )

    def _validate_and_dedupe_seeds(
        self,
        seed_nodes: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, list[int]], int]:
        validated_seeds: dict[str, torch.Tensor] = {}
        unique_seeds: dict[str, list[int]] = {}
        batch_size = 0

        for node_type, seed_tensor in seed_nodes.items():
            if not isinstance(seed_tensor, torch.Tensor):
                raise TypeError(
                    f"Seed nodes for '{node_type}' must be a torch.Tensor, "
                    f"got {type(seed_tensor).__name__}"
                )
            if seed_tensor.dtype in (
                torch.bool,
                torch.float16,
                torch.float32,
                torch.float64,
                torch.complex64,
                torch.complex128,
            ):
                raise TypeError(
                    f"Seed node tensor must have integer dtype, got {seed_tensor.dtype}"
                )

            flat_seeds = seed_tensor.flatten()
            if flat_seeds.numel() > 0:
                if (flat_seeds < 0).any():
                    raise ValueError(
                        f"Entity IDs for '{node_type}' must be non-negative integers"
                    )
                long_seeds = flat_seeds.to(torch.long)
                validated_seeds[node_type] = long_seeds
                unique_seeds[node_type] = sorted(torch.unique(long_seeds).tolist())
                batch_size = max(batch_size, len(long_seeds))
            else:
                validated_seeds[node_type] = torch.empty(0, dtype=torch.long)
                unique_seeds[node_type] = []

        total_unique_seeds = sum(len(s) for s in unique_seeds.values())
        if self.max_nodes is not None and total_unique_seeds > self.max_nodes:
            unique_user_count = len(unique_seeds.get(NODE_USER, []))
            unique_host_count = len(unique_seeds.get(NODE_HOST, []))
            raise ValueError(
                f"Unique seed node count ({unique_user_count} users, {unique_host_count} hosts) "
                f"exceeds sampler max_nodes ({self.max_nodes}). "
                "Reduce batch size or increase max_nodes."
            )

        return validated_seeds, unique_seeds, batch_size

    def sample_causal_neighborhood(
        self,
        full_graph: HeteroData | SnapshotBundle | None,
        seed_nodes: dict[str, torch.Tensor],
        query_time: float | None = None,
        provenance_context: SnapshotProvenanceContext | None = None,
        tracker: TemporalGraphTracker | None = None,
        rng_generator: torch.Generator | None = None,
        effective_seed: int | None = None,
    ) -> CausalNeighborSubgraph:
        """Sample causally valid multi-hop neighborhood around target seed entities.

        Args:
            full_graph: Source snapshot (SnapshotBundle or HeteroData) representing G_<t,
                or None when querying an incremental compact TemporalGraphTracker directly.
            seed_nodes: Dict mapping node type ('user', 'host') to 1D integer tensor of seed IDs.
            query_time: Event timestamp t. Sampled edges must strictly satisfy edge_time < t.
            provenance_context: Optional provenance token verifying snapshot authenticity.
            tracker: Optional compact TemporalGraphTracker for O(seeds * fanout^2) sampling.
            rng_generator: Optional isolated generator for deterministic per-chunk/slice RNG.
            effective_seed: Optional deterministic chunk/slice seed recorded in provenance.

        Returns:
            CausalNeighborSubgraph with sliced HeteroData, remapped seed indices, and provenance.
        """
        active_gen = rng_generator if rng_generator is not None else self._generator
        used_seed = int(effective_seed) if effective_seed is not None else self.seed

        if full_graph is None:
            if tracker is None or not getattr(tracker, "compact_mode", False):
                raise ValueError(
                    "full_graph=None requires a TemporalGraphTracker(compact_mode=True) instance."
                )
            return self._sample_from_compact_tracker(
                tracker=tracker,
                seed_nodes=seed_nodes,
                query_time=query_time,
                provenance_context=provenance_context,
                rng_generator=active_gen,
                effective_seed=effective_seed,
            )

        # 1. Extract and validate snapshot provenance
        if isinstance(full_graph, SnapshotBundle):
            graph = full_graph.graph
            bundle_prov = full_graph.provenance
        else:
            graph = full_graph
            bundle_prov = getattr(full_graph, "provenance", None)

        effective_prov = provenance_context or bundle_prov
        if provenance_context is not None and bundle_prov is not None:
            if bundle_prov.tracker_instance_id != provenance_context.tracker_instance_id:
                raise ValueError(
                    f"Provenance mismatch: bundle tracker_instance_id "
                    f"'{bundle_prov.tracker_instance_id}' != context tracker_instance_id "
                    f"'{provenance_context.tracker_instance_id}'."
                )
            if bundle_prov.committed_generation != provenance_context.committed_generation:
                raise ValueError(
                    f"Generation mismatch: bundle committed_generation "
                    f"({bundle_prov.committed_generation}) != context committed_generation "
                    f"({provenance_context.committed_generation})."
                )
            if bundle_prov.snapshot_time != provenance_context.snapshot_time:
                raise ValueError(
                    f"Timestamp mismatch: bundle snapshot_time ({bundle_prov.snapshot_time}) "
                    f"!= context snapshot_time ({provenance_context.snapshot_time})."
                )
            if bundle_prov.last_committed_time != provenance_context.last_committed_time:
                raise ValueError(
                    f"Watermark mismatch: bundle last_committed_time "
                    f"({bundle_prov.last_committed_time}) != context last_committed_time "
                    f"({provenance_context.last_committed_time})."
                )

        if effective_prov is not None:
            if (
                hasattr(graph, "tracker_instance_id")
                and graph.tracker_instance_id != effective_prov.tracker_instance_id
            ):
                raise ValueError(
                    f"Provenance mismatch: graph belongs to tracker '{graph.tracker_instance_id}', "
                    "but provenance token specifies tracker "
                    f"'{effective_prov.tracker_instance_id}'."
                )
            if (
                hasattr(graph, "committed_generation")
                and graph.committed_generation != effective_prov.committed_generation
            ):
                raise ValueError(
                    f"Generation mismatch: graph generation ({graph.committed_generation}) "
                    f"!= provenance token generation ({effective_prov.committed_generation})."
                )
            if (
                hasattr(graph, "snapshot_time")
                and graph.snapshot_time != effective_prov.snapshot_time
            ):
                raise ValueError(
                    f"Timestamp mismatch: graph snapshot_time ({graph.snapshot_time}) "
                    f"!= provenance token snapshot_time ({effective_prov.snapshot_time})."
                )
            if (
                hasattr(graph, "last_committed_time")
                and graph.last_committed_time != effective_prov.last_committed_time
            ):
                raise ValueError(
                    f"Graph watermark mismatch: graph last_committed_time "
                    f"({graph.last_committed_time}) != provenance token last_committed_time "
                    f"({effective_prov.last_committed_time})."
                )

        # 2. Determine effective query timestamp and enforce causal watermark
        if query_time is not None:
            valid_query_time = validate_finite_timestamp(query_time)
            if hasattr(graph, "snapshot_time") and graph.snapshot_time != valid_query_time:
                raise ValueError(
                    f"Temporal causality violation: HeteroData snapshot_time "
                    f"({graph.snapshot_time}) must exactly match query_time "
                    f"({valid_query_time}). Stale or future snapshots prohibited."
                )
            effective_query_time = valid_query_time
        elif hasattr(graph, "snapshot_time"):
            effective_query_time = validate_finite_timestamp(graph.snapshot_time)
        elif effective_prov is not None:
            effective_query_time = validate_finite_timestamp(effective_prov.snapshot_time)
        else:
            raise ValueError(
                "query_time must be provided either directly or via snapshot metadata."
            )

        if (
            hasattr(graph, "last_committed_time")
            and graph.last_committed_time >= effective_query_time
        ):
            raise ValueError(
                f"Temporal causality violation: last_committed_time ({graph.last_committed_time}) "
                "is not strictly earlier than snapshot_time / query_time "
                f"({effective_query_time}). "
                "Graph contains committed events from active or future timestamp batch."
            )
        if (
            effective_prov is not None
            and effective_prov.last_committed_time >= effective_query_time
        ):
            raise ValueError(
                f"Temporal causality violation: last_committed_time "
                f"({effective_prov.last_committed_time}) is not strictly earlier than "
                f"snapshot_time / query_time ({effective_query_time}). "
                "Graph contains committed events from active or future timestamp batch."
            )

        # 3. Seed node validation and set-based deduplication
        validated_seeds: dict[str, torch.Tensor] = {}
        unique_seeds: dict[str, list[int]] = {}
        batch_size = 0

        for node_type, seed_tensor in seed_nodes.items():
            if not isinstance(seed_tensor, torch.Tensor):
                raise TypeError(
                    f"Seed nodes for '{node_type}' must be a torch.Tensor, "
                    f"got {type(seed_tensor).__name__}"
                )
            if seed_tensor.dtype in (
                torch.bool,
                torch.float16,
                torch.float32,
                torch.float64,
                torch.complex64,
                torch.complex128,
            ):
                raise TypeError(
                    f"Seed node tensor must have integer dtype, got {seed_tensor.dtype}"
                )

            flat_seeds = seed_tensor.flatten()
            if flat_seeds.numel() > 0:
                if (flat_seeds < 0).any():
                    raise ValueError(
                        f"Entity IDs for '{node_type}' must be non-negative integers"
                    )
                long_seeds = flat_seeds.to(torch.long)
                validated_seeds[node_type] = long_seeds
                unique_seeds[node_type] = sorted(torch.unique(long_seeds).tolist())
                batch_size = max(batch_size, len(long_seeds))
            else:
                validated_seeds[node_type] = torch.empty(0, dtype=torch.long)
                unique_seeds[node_type] = []

        total_unique_seeds = sum(len(s) for s in unique_seeds.values())
        if self.max_nodes is not None and total_unique_seeds > self.max_nodes:
            unique_user_count = len(unique_seeds.get(NODE_USER, []))
            unique_host_count = len(unique_seeds.get(NODE_HOST, []))
            raise ValueError(
                f"Unique seed node count ({unique_user_count} users, {unique_host_count} hosts) "
                f"exceeds sampler max_nodes ({self.max_nodes}). "
                "Reduce batch size or increase max_nodes."
            )

        # 4. Build causally filtered incident edge index from source snapshot
        # Strictly exclude any edge where last_seen_time >= effective_query_time
        adj: dict[tuple[str, str, str], dict[int, list[tuple[int, torch.Tensor]]]] = {}
        for rel in ALL_RELATIONS:
            if rel in graph.edge_types and graph[rel].edge_index.size(1) > 0:
                edge_idx = graph[rel].edge_index
                edge_at = graph[rel].edge_attr

                # Column index 2 is ATTR_LAST_SEEN_TIME
                if edge_at is not None and edge_at.size(1) > 2:
                    causal_mask = edge_at[:, 2] < effective_query_time
                else:
                    causal_mask = torch.ones(
                        edge_idx.size(1), dtype=torch.bool, device=edge_idx.device
                    )

                if causal_mask.any():
                    valid_idx = edge_idx[:, causal_mask]
                    valid_at = edge_at[causal_mask] if edge_at is not None else None
                    src_nodes = valid_idx[0].tolist()
                    dst_nodes = valid_idx[1].tolist()

                    rel_adj: dict[int, list[tuple[int, torch.Tensor]]] = {}
                    for i in range(len(src_nodes)):
                        s = src_nodes[i]
                        d = dst_nodes[i]
                        at = (
                            valid_at[i]
                            if valid_at is not None
                            else torch.zeros(EDGE_FEATURE_DIM)
                        )
                        if s not in rel_adj:
                            rel_adj[s] = []
                        rel_adj[s].append((d, at))

                    # Sort incident candidates for deterministic tie-breaking
                    for s in rel_adj:
                        rel_adj[s].sort(key=lambda item: item[0])
                    adj[rel] = rel_adj
                else:
                    adj[rel] = {}
            else:
                adj[rel] = {}

        # 5. Multi-hop expansion with canonical logical keys and atomic paired retain
        sampled_nodes: dict[str, set[int]] = {
            NODE_USER: set(unique_seeds.get(NODE_USER, [])),
            NODE_HOST: set(unique_seeds.get(NODE_HOST, [])),
        }
        frontier_nodes: dict[str, set[int]] = {
            NODE_USER: set(unique_seeds.get(NODE_USER, [])),
            NODE_HOST: set(unique_seeds.get(NODE_HOST, [])),
        }
        visited_logical_edges: set[tuple[str, int, int]] = set()
        retained_edges: dict[
            tuple[str, str, str], list[tuple[int, int, torch.Tensor]]
        ] = {rel: [] for rel in ALL_RELATIONS}

        for hop_idx, fanout_k in enumerate(self.fanout):
            next_frontier: dict[str, set[int]] = {
                NODE_USER: set(),
                NODE_HOST: set(),
            }

            for src_type in NODE_TYPES:
                active_nodes = sorted(list(frontier_nodes[src_type]))
                incident_rels = [
                    r for r in ALL_RELATIONS if r[0] == src_type and r in graph.edge_types
                ]

                for rel in incident_rels:
                    for u in active_nodes:
                        available = adj[rel].get(u, [])
                        candidates = []
                        for v, attr in available:
                            (
                                log_key,
                                fwd_rel,
                                rev_rel,
                                fwd_pair,
                                rev_pair,
                            ) = _canonical_edge_info(rel, u, v)
                            if log_key not in visited_logical_edges:
                                candidates.append(
                                    (
                                        v,
                                        attr,
                                        log_key,
                                        fwd_rel,
                                        rev_rel,
                                        fwd_pair,
                                        rev_pair,
                                    )
                                )

                        if not candidates:
                            continue

                        if len(candidates) <= fanout_k:
                            selected = candidates
                        else:
                            if self.strategy == NeighborSamplingStrategy.DEGREE_AWARE:
                                weights = torch.tensor(
                                    [
                                        float(c[1][0].item()) + 1.0
                                        for c in candidates
                                    ],
                                    dtype=torch.float32,
                                )
                                sel_idx = torch.multinomial(
                                    weights,
                                    fanout_k,
                                    replacement=False,
                                    generator=active_gen,
                                ).tolist()
                                selected = [candidates[i] for i in sel_idx]
                            else:
                                perm = torch.randperm(
                                    len(candidates), generator=active_gen
                                )[:fanout_k].tolist()
                                selected = [candidates[i] for i in perm]

                        for (
                            v,
                            attr,
                            log_key,
                            fwd_rel,
                            rev_rel,
                            fwd_pair,
                            rev_pair,
                        ) in selected:
                            if log_key in visited_logical_edges:
                                continue

                            # Calculate edge cost: forward and reverse counterpart
                            edge_cost = 0
                            if fwd_rel in graph.edge_types:
                                edge_cost += 1
                            if rev_rel in graph.edge_types:
                                edge_cost += 1

                            current_edge_count = sum(
                                len(el) for el in retained_edges.values()
                            )
                            if (
                                self.max_edges is not None
                                and (current_edge_count + edge_cost) > self.max_edges
                            ):
                                self.metrics.subgraph_truncation_event_count += 1
                                self.metrics.dropped_edges_count += edge_cost
                                continue

                            # Calculate node cost
                            dst_type = rel[2]
                            new_nodes_needed = 0
                            if u not in sampled_nodes[src_type]:
                                new_nodes_needed += 1
                            if v not in sampled_nodes[dst_type]:
                                new_nodes_needed += 1

                            current_node_count = sum(
                                len(nl) for nl in sampled_nodes.values()
                            )
                            if (
                                self.max_nodes is not None
                                and (current_node_count + new_nodes_needed)
                                > self.max_nodes
                            ):
                                self.metrics.subgraph_truncation_event_count += 1
                                self.metrics.dropped_nodes_count += new_nodes_needed
                                continue

                            # Atomically retain forward and reverse edges
                            visited_logical_edges.add(log_key)
                            if fwd_rel in graph.edge_types:
                                retained_edges[fwd_rel].append(
                                    (fwd_pair[0], fwd_pair[1], attr)
                                )
                            if rev_rel in graph.edge_types:
                                retained_edges[rev_rel].append(
                                    (rev_pair[0], rev_pair[1], attr)
                                )

                            sampled_nodes[src_type].add(u)
                            sampled_nodes[dst_type].add(v)
                            next_frontier[dst_type].add(v)

                            if hop_idx == 0:
                                self.metrics.hop1_sampled_edges += edge_cost
                            elif hop_idx == 1:
                                self.metrics.hop2_sampled_edges += edge_cost

            frontier_nodes = next_frontier

        # 6. Sliced HeteroData instantiation and index remapping
        subgraph_data = HeteroData()
        global_to_local: dict[str, dict[int, int]] = {
            NODE_USER: {},
            NODE_HOST: {},
        }

        for ntype in NODE_TYPES:
            node_ids = sorted(list(sampled_nodes[ntype]))
            num_subgraph_nodes = len(node_ids)
            global_to_local[ntype] = {gid: idx for idx, gid in enumerate(node_ids)}

            feat_dim = NODE_FEATURE_DIM
            if num_subgraph_nodes == 0:
                subgraph_data[ntype].x = torch.empty(
                    (0, feat_dim), dtype=torch.float32
                )
                subgraph_data[ntype].node_id = torch.empty(0, dtype=torch.long)
            else:
                feats = torch.zeros(
                    (num_subgraph_nodes, feat_dim), dtype=torch.float32
                )
                if (
                    ntype in graph.node_types
                    and hasattr(graph[ntype], "x")
                    and graph[ntype].x is not None
                ):
                    gx = graph[ntype].x
                    for local_idx, gid in enumerate(node_ids):
                        if gid < gx.size(0):
                            feats[local_idx] = gx[gid]
                subgraph_data[ntype].x = feats
                subgraph_data[ntype].node_id = torch.tensor(
                    node_ids, dtype=torch.long
                )

        # Remap Seed Node Dict
        seed_node_dict: dict[str, torch.Tensor] = {}
        for ntype, seed_tensor in validated_seeds.items():
            if seed_tensor.numel() == 0:
                seed_node_dict[ntype] = torch.empty(0, dtype=torch.long)
            else:
                local_indices = [
                    global_to_local[ntype][int(s)] for s in seed_tensor.tolist()
                ]
                seed_node_dict[ntype] = torch.tensor(
                    local_indices, dtype=torch.long
                )

        # Remap Edge Tensors
        for rel in graph.edge_types:
            src_type, _, dst_type = rel
            edges = retained_edges.get(rel, [])
            if not edges:
                subgraph_data[rel].edge_index = torch.empty((2, 0), dtype=torch.long)
                subgraph_data[rel].edge_attr = torch.empty(
                    (0, EDGE_FEATURE_DIM), dtype=torch.float32
                )
            else:
                src_local = [global_to_local[src_type][e[0]] for e in edges]
                dst_local = [global_to_local[dst_type][e[1]] for e in edges]
                edge_index = torch.tensor([src_local, dst_local], dtype=torch.long)
                edge_attr = torch.stack([e[2] for e in edges], dim=0).to(
                    torch.float32
                )
                subgraph_data[rel].edge_index = edge_index
                subgraph_data[rel].edge_attr = edge_attr

        # Attach provenance to subgraph_data
        subgraph_data.snapshot_time = effective_query_time
        tracker_id = ""
        gen = 0
        last_comm = 0.0

        if effective_prov is not None:
            tracker_id = effective_prov.tracker_instance_id
            gen = effective_prov.committed_generation
            last_comm = effective_prov.last_committed_time
        elif hasattr(graph, "tracker_instance_id"):
            tracker_id = getattr(graph, "tracker_instance_id", "")
            gen = getattr(graph, "committed_generation", 0)
            last_comm = getattr(graph, "last_committed_time", 0.0)

        subgraph_data.tracker_instance_id = tracker_id
        subgraph_data.committed_generation = gen
        subgraph_data.last_committed_time = last_comm

        return CausalNeighborSubgraph(
            subgraph_data=subgraph_data,
            seed_node_dict=seed_node_dict,
            batch_size=batch_size,
            query_time=effective_query_time,
            tracker_instance_id=tracker_id,
            committed_generation=gen,
            fanout=list(self.fanout),
            seed=used_seed,
        )

    def _sample_from_compact_tracker(
        self,
        tracker: TemporalGraphTracker,
        seed_nodes: dict[str, torch.Tensor],
        query_time: float | None = None,
        provenance_context: SnapshotProvenanceContext | None = None,
        rng_generator: torch.Generator | None = None,
        effective_seed: int | None = None,
    ) -> CausalNeighborSubgraph:
        """Sample strictly causal k-hop neighborhood directly from compact tracker adjacency."""
        topology = self._sample_topology_csr(
            tracker=tracker,
            seed_nodes=seed_nodes,
            query_time=query_time,
            provenance_context=provenance_context,
            rng_generator=rng_generator,
            effective_seed=effective_seed,
        )
        return self._materialize_subgraph_tensors(tracker=tracker, topology=topology)

    def _sample_topology_csr(
        self,
        tracker: TemporalGraphTracker,
        seed_nodes: dict[str, torch.Tensor],
        query_time: float | None = None,
        provenance_context: SnapshotProvenanceContext | None = None,
        rng_generator: torch.Generator | None = None,
        effective_seed: int | None = None,
        early_abort_edges: int | None = None,
    ) -> TopologyResult:
        """Execute integer-only O(k) CSR neighborhood selection without building PyG tensors."""
        self.metrics.preflight_probes_count += 1
        active_gen = rng_generator if rng_generator is not None else self._generator
        used_seed = int(effective_seed) if effective_seed is not None else self.seed
        if query_time is not None:
            effective_query_time = validate_finite_timestamp(query_time)
        elif provenance_context is not None:
            effective_query_time = validate_finite_timestamp(provenance_context.snapshot_time)
        else:
            raise ValueError("query_time must be provided when sampling from tracker directly.")

        if provenance_context is not None:
            if provenance_context.tracker_instance_id != tracker.tracker_instance_id:
                raise ValueError(
                    f"Provenance mismatch: context '{provenance_context.tracker_instance_id}' "
                    f"!= tracker '{tracker.tracker_instance_id}'."
                )
            if provenance_context.committed_generation != tracker.committed_generation:
                raise ValueError(
                    f"Generation mismatch: context ({provenance_context.committed_generation}) "
                    f"!= tracker ({tracker.committed_generation})."
                )
            if provenance_context.snapshot_time != effective_query_time:
                raise ValueError(
                    f"Timestamp mismatch: context ({provenance_context.snapshot_time}) "
                    f"!= query_time ({effective_query_time})."
                )
            if provenance_context.last_committed_time != tracker.last_committed_time:
                raise ValueError(
                    f"Watermark mismatch: context ({provenance_context.last_committed_time}) "
                    f"!= tracker ({tracker.last_committed_time})."
                )

        if tracker.last_committed_time >= effective_query_time:
            raise ValueError(
                f"Temporal causality violation: last_committed ({tracker.last_committed_time}) "
                f"is not strictly earlier than query_time ({effective_query_time}). "
                "Tracker contains committed events from active or future timestamp batch."
            )

        validated_seeds, unique_seeds, batch_size = self._validate_and_dedupe_seeds(seed_nodes)

        edge_history = tracker.edge_history
        is_uniform = self.strategy != NeighborSamplingStrategy.DEGREE_AWARE
        is_cpp_csr_mode = (
            self.rng_backend == CPP_CSR_BACKEND and self.rng_algorithm == SPLITMIX64_ALGORITHM
        )
        max_edges = self.max_edges
        max_nodes = self.max_nodes
        abort_limit = int(early_abort_edges) if early_abort_edges is not None else -1

        u_list = unique_seeds.get(NODE_USER, [])
        h_list = unique_seeds.get(NODE_HOST, [])
        seeds_fit_u32 = (not u_list or u_list[-1] <= 0xFFFFFFFF) and (
            not h_list or h_list[-1] <= 0xFFFFFFFF
        )

        # Native C++17/OpenMP fast path (zero Python per-node loops, exact parity guarantees)
        if (
            is_uniform
            and max_edges is None
            and max_nodes is None
            and edge_history.compact_monotonic
            and seeds_fit_u32
        ):
            ws = self._get_native_ws()
            if ws is not None:
                csr_buffers, store_buffers = edge_history.get_csr_relation_buffers()
                seed_u_arr = np.asarray(u_list, dtype=np.uint32)
                seed_h_arr = np.asarray(h_list, dtype=np.uint32)
                fanout_arr = np.asarray(self.fanout, dtype=np.int64)

                if is_cpp_csr_mode:
                    native_mode = 1
                    fixed_seed = (
                        int(effective_seed)
                        if effective_seed is not None
                        else self._next_cpp_probe_seed()
                    )
                    seed_cb = None
                else:
                    native_mode = 0
                    fixed_seed = 0

                    def _lazy_torch_seed() -> int:
                        return int(
                            torch.randint(
                                0,
                                1 << 62,
                                (1,),
                                generator=active_gen,
                                dtype=torch.int64,
                            ).item()
                        )

                    seed_cb = _lazy_torch_seed

                stats, out_u, out_h, e_src, e_dst, e_slot = ws.sample_topology(
                    csr_buffers=csr_buffers,
                    store_buffers=store_buffers,
                    seed_users_u32=seed_u_arr,
                    seed_hosts_u32=seed_h_arr,
                    fanout_arr=fanout_arr,
                    eff_query_time=effective_query_time,
                    early_abort_edges=abort_limit,
                    mode=native_mode,
                    fixed_seed=fixed_seed,
                    seed_callback=seed_cb,
                    omp_min_frontier=self._omp_min_frontier,
                )

                self.metrics.neighbors_examined_count += int(stats.neighbors_examined)
                self.metrics.neighbors_selected_count += int(stats.neighbors_selected)
                self.metrics.rejection_fallback_count += int(stats.rejection_fallback_count)
                self.metrics.hop1_sampled_edges += int(stats.hop1_sampled_edges)
                self.metrics.hop2_sampled_edges += int(stats.hop2_sampled_edges)

                return TopologyResult(
                    validated_seeds=validated_seeds,
                    sampled_nodes={NODE_USER: out_u, NODE_HOST: out_h},
                    rel_edges_src=e_src,
                    rel_edges_dst=e_dst,
                    rel_edges_slot=e_slot,
                    total_edges=int(stats.total_edges),
                    total_nodes=int(stats.total_nodes),
                    batch_size=batch_size,
                    effective_query_time=effective_query_time,
                    effective_seed=fixed_seed if is_cpp_csr_mode else used_seed,
                    aborted_early=bool(stats.aborted_early),
                )

        # Pure-Python/NumPy fallback (also supports exact cpp_csr splitmix64 and torch_legacy)
        sampled_nodes: dict[str, set[int]] = {
            NODE_USER: set(u_list),
            NODE_HOST: set(h_list),
        }
        frontier_nodes: dict[str, set[int]] = {
            NODE_USER: set(u_list),
            NODE_HOST: set(h_list),
        }
        visited_sets: tuple[set[int], set[int], set[int]] = (set(), set(), set())
        rel_edges_src: tuple[list[int], list[int], list[int]] = ([], [], [])
        rel_edges_dst: tuple[list[int], list[int], list[int]] = ([], [], [])
        rel_edges_slot: tuple[list[int], list[int], list[int]] = ([], [], [])

        current_edge_count = 0
        current_node_count = sum(len(nl) for nl in sampled_nodes.values())

        lazy_rng = _LazySplitMix64(active_gen) if (is_uniform and not is_cpp_csr_mode) else None
        cpp_probe_seed = (
            (int(effective_seed) if effective_seed is not None else self._next_cpp_probe_seed())
            if (is_uniform and is_cpp_csr_mode)
            else 0
        )
        num_hops = len(self.fanout)
        incident_map = {
            nt: tuple((ALL_RELATIONS.index(r), r) for r in ALL_RELATIONS if r[0] == nt)
            for nt in NODE_TYPES
        }
        compact_csr = edge_history.compact_monotonic
        aborted_early = False

        for hop_idx, fanout_k in enumerate(self.fanout):
            if aborted_early:
                break
            if fanout_k <= 0:
                frontier_nodes = {NODE_USER: set(), NODE_HOST: set()}
                continue

            need_next_frontier = (hop_idx + 1) < num_hops
            next_frontier: dict[str, set[int]] = (
                {NODE_USER: set(), NODE_HOST: set()} if need_next_frontier else {}
            )

            for src_type in NODE_TYPES:
                if aborted_early:
                    break
                src_frontier = frontier_nodes[src_type]
                if not src_frontier:
                    continue
                active_nodes = sorted(src_frontier)
                src_sampled = sampled_nodes[src_type]

                for full_rel_idx, rel in incident_map[src_type]:
                    if aborted_early:
                        break
                    rel_idx, is_rev, _, _ = _RELATION_SPECS[rel]
                    fwd_store, _ = edge_history.get_forward_store(rel)
                    last_seen_arr = fwd_store.last_seen
                    count_arr = fwd_store.count
                    visited_set = visited_sets[rel_idx]

                    dst_type = rel[2]
                    dst_sampled = sampled_nodes[dst_type]
                    dst_next = next_frontier[dst_type] if need_next_frontier else None
                    edge_src_out = rel_edges_src[rel_idx]
                    edge_dst_out = rel_edges_dst[rel_idx]
                    edge_slot_out = rel_edges_slot[rel_idx]

                    if compact_csr:
                        rel_view = edge_history._csr[rel]
                        indptr = rel_view.base_indptr
                        indptr_max = len(indptr) - 1
                        base_nbr = rel_view.base_nbr
                        base_slot = rel_view.base_slot
                        empty_nbr = base_nbr[0:0]
                        empty_slot = base_slot[0:0]
                        has_sealed = rel_view.sealed_count > 0
                        sealed_max = len(rel_view.sealed_indptr) - 1 if has_sealed else 0
                        t_committed_len = rel_view.committed_tail_len
                        has_tail = t_committed_len > 0
                        t_head = rel_view.tail_head
                        t_node_cap = rel_view.tail_node_cap

                    for u in active_nodes:
                        if compact_csr:
                            if 0 <= u < indptr_max:
                                b_s = int(indptr[u])
                                b_e = int(indptr[u + 1])
                                b_nbr = base_nbr[b_s:b_e]
                                b_slot = base_slot[b_s:b_e]
                            else:
                                b_nbr = empty_nbr
                                b_slot = empty_slot
                            if (not has_sealed or u >= sealed_max) and (
                                not has_tail or u >= t_node_cap or int(t_head[u]) < 0
                            ):
                                d_nbr: np.ndarray | list[int] = empty_nbr
                                d_slot: np.ndarray | list[int] = empty_slot
                            else:
                                d_nbr, d_slot = rel_view.get_committed_node_delta(u)
                        else:
                            b_nbr, b_slot, d_nbr, d_slot = edge_history.get_neighbor_slices(rel, u)

                        if not b_nbr.size and not len(d_nbr):
                            continue

                        if is_uniform:
                            if is_cpp_csr_mode:
                                node_seed = (
                                    cpp_probe_seed
                                    ^ (hop_idx << 56)
                                    ^ (full_rel_idx << 48)
                                    ^ ((u * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
                                ) & 0xFFFFFFFFFFFFFFFF
                                z = (
                                    (node_seed ^ (node_seed >> 30)) * 0xBF58476D1CE4E5B9
                                ) & 0xFFFFFFFFFFFFFFFF
                                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                                mixed = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
                                node_rng = _LazySplitMix64(active_gen)
                                node_rng._state = mixed
                                node_rng._initialized = True
                                active_node_rng = node_rng
                            else:
                                assert lazy_rng is not None
                                active_node_rng = lazy_rng

                            selected, examined, used_fallback = _sample_uniform_csr_neighbors(
                                u=u,
                                is_rev=is_rev,
                                b_nbr=b_nbr,
                                b_slot=b_slot,
                                d_nbr=d_nbr,
                                d_slot=d_slot,
                                last_seen_arr=last_seen_arr,
                                eff_query_time=effective_query_time,
                                visited_set=visited_set,
                                fanout_k=fanout_k,
                                rng=active_node_rng,
                            )
                            if used_fallback:
                                self.metrics.rejection_fallback_count += 1
                        else:
                            selected, examined = _select_degree_aware_csr_neighbors(
                                u=u,
                                is_rev=is_rev,
                                b_nbr=b_nbr,
                                b_slot=b_slot,
                                d_nbr=d_nbr,
                                d_slot=d_slot,
                                last_seen_arr=last_seen_arr,
                                count_arr=count_arr,
                                eff_query_time=effective_query_time,
                                visited_set=visited_set,
                                fanout_k=fanout_k,
                                active_gen=active_gen,
                            )

                        self.metrics.neighbors_examined_count += examined
                        if not selected:
                            continue

                        for v, slot, packed_key, fwd_src, fwd_dst in selected:
                            if packed_key in visited_set:
                                continue

                            edge_cost = 2
                            if (
                                max_edges is not None
                                and (current_edge_count + edge_cost) > max_edges
                            ):
                                self.metrics.subgraph_truncation_event_count += 1
                                self.metrics.dropped_edges_count += edge_cost
                                continue

                            if max_nodes is not None:
                                new_nodes_needed = (
                                    (0 if u in src_sampled else 1)
                                    + (0 if v in dst_sampled else 1)
                                )
                                if (current_node_count + new_nodes_needed) > max_nodes:
                                    self.metrics.subgraph_truncation_event_count += 1
                                    self.metrics.dropped_nodes_count += new_nodes_needed
                                    continue

                            visited_set.add(packed_key)
                            edge_src_out.append(fwd_src)
                            edge_dst_out.append(fwd_dst)
                            edge_slot_out.append(slot)
                            current_edge_count += edge_cost
                            self.metrics.neighbors_selected_count += 1

                            if u not in src_sampled:
                                src_sampled.add(u)
                                current_node_count += 1
                            if v not in dst_sampled:
                                dst_sampled.add(v)
                                current_node_count += 1
                            if dst_next is not None:
                                dst_next.add(v)

                            if hop_idx == 0:
                                self.metrics.hop1_sampled_edges += edge_cost
                            elif hop_idx == 1:
                                self.metrics.hop2_sampled_edges += edge_cost

                            if (
                                early_abort_edges is not None
                                and current_edge_count > early_abort_edges
                            ):
                                aborted_early = True
                                break
                        if aborted_early:
                            break

            if need_next_frontier and not aborted_early:
                frontier_nodes = next_frontier

        return TopologyResult(
            validated_seeds=validated_seeds,
            sampled_nodes=sampled_nodes,
            rel_edges_src=rel_edges_src,
            rel_edges_dst=rel_edges_dst,
            rel_edges_slot=rel_edges_slot,
            total_edges=current_edge_count,
            total_nodes=current_node_count,
            batch_size=batch_size,
            effective_query_time=effective_query_time,
            effective_seed=cpp_probe_seed if is_cpp_csr_mode else used_seed,
            aborted_early=aborted_early,
        )

    def _materialize_subgraph_tensors(
        self,
        tracker: TemporalGraphTracker,
        topology: TopologyResult,
    ) -> CausalNeighborSubgraph:
        """Materialize HeteroData, features, and edge attributes once from TopologyResult."""
        self.metrics.heterodata_materializations_count += 1
        self.metrics.feature_gathers_count += 1

        effective_query_time = topology.effective_query_time
        edge_history = tracker.edge_history
        subgraph_data = HeteroData()
        sorted_nodes_np: dict[str, np.ndarray] = {}
        node_luts: dict[str, np.ndarray | None] = {}

        for ntype in NODE_TYPES:
            raw_nodes_entry = topology.sampled_nodes[ntype]
            if isinstance(raw_nodes_entry, np.ndarray):
                node_ids_np = raw_nodes_entry
            else:
                node_ids_np = np.array(sorted(raw_nodes_entry), dtype=np.int64)
            sorted_nodes_np[ntype] = node_ids_np
            node_luts[ntype] = _build_gid_lut(node_ids_np)
            if node_ids_np.size == 0:
                subgraph_data[ntype].x = torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32)
                subgraph_data[ntype].node_id = torch.empty(0, dtype=torch.long)
            else:
                if ntype == NODE_USER:
                    feat_np = tracker.get_user_structural_features_batch(node_ids_np)
                else:
                    feat_np = tracker.get_host_structural_features_batch(node_ids_np)
                subgraph_data[ntype].x = torch.from_numpy(feat_np)
                subgraph_data[ntype].node_id = torch.from_numpy(node_ids_np)

        seed_node_dict: dict[str, torch.Tensor] = {}
        for ntype, seed_tensor in topology.validated_seeds.items():
            if seed_tensor.numel() == 0:
                seed_node_dict[ntype] = torch.empty(0, dtype=torch.long)
            else:
                seed_gids_np = seed_tensor.detach().cpu().numpy().astype(np.int64, copy=False)
                seed_local_np = _remap_ids_vectorized(
                    sorted_nodes_np[ntype], seed_gids_np, lut=node_luts[ntype]
                )
                seed_node_dict[ntype] = torch.from_numpy(
                    np.ascontiguousarray(seed_local_np, dtype=np.int64)
                )

        for rel_idx, (fwd_rel, rev_rel) in enumerate(_LOGICAL_REL_PAIRS):
            f_src_type, _, f_dst_type = fwd_rel
            raw_src = topology.rel_edges_src[rel_idx]
            src_is_empty = (
                (raw_src.size == 0) if isinstance(raw_src, np.ndarray) else (not raw_src)
            )
            if src_is_empty:
                empty_idx = torch.empty((2, 0), dtype=torch.long)
                empty_attr = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)
                subgraph_data[fwd_rel].edge_index = empty_idx
                subgraph_data[fwd_rel].edge_attr = empty_attr
                subgraph_data[rev_rel].edge_index = empty_idx.clone()
                subgraph_data[rev_rel].edge_attr = empty_attr.clone()
                continue

            fwd_store, _ = edge_history.get_forward_store(fwd_rel)
            raw_dst = topology.rel_edges_dst[rel_idx]
            raw_slot = topology.rel_edges_slot[rel_idx]
            src_gids = (
                raw_src if isinstance(raw_src, np.ndarray) else np.asarray(raw_src, dtype=np.int64)
            )
            dst_gids = (
                raw_dst if isinstance(raw_dst, np.ndarray) else np.asarray(raw_dst, dtype=np.int64)
            )
            slots_np = (
                raw_slot
                if isinstance(raw_slot, np.ndarray)
                else np.asarray(raw_slot, dtype=np.int64)
            )

            local_src_np = _remap_ids_vectorized(
                sorted_nodes_np[f_src_type], src_gids, lut=node_luts[f_src_type]
            )
            local_dst_np = _remap_ids_vectorized(
                sorted_nodes_np[f_dst_type], dst_gids, lut=node_luts[f_dst_type]
            )
            local_src_t = torch.from_numpy(np.ascontiguousarray(local_src_np, dtype=np.int64))
            local_dst_t = torch.from_numpy(np.ascontiguousarray(local_dst_np, dtype=np.int64))

            e_len = int(src_gids.shape[0])
            edge_attr_np = np.empty((e_len, EDGE_FEATURE_DIM), dtype=np.float32)
            edge_attr_np[:, 0] = fwd_store.count[slots_np]
            edge_attr_np[:, 1] = fwd_store.first_seen[slots_np]
            last_raw = fwd_store.last_seen[slots_np]
            edge_attr_np[:, 2] = last_raw
            edge_attr_np[:, 3] = np.log1p(np.maximum(0.0, effective_query_time - last_raw))
            edge_attr_t = torch.from_numpy(edge_attr_np)

            subgraph_data[fwd_rel].edge_index = torch.stack((local_src_t, local_dst_t), dim=0)
            subgraph_data[fwd_rel].edge_attr = edge_attr_t
            subgraph_data[rev_rel].edge_index = torch.stack((local_dst_t, local_src_t), dim=0)
            subgraph_data[rev_rel].edge_attr = edge_attr_t.clone()

        subgraph_data.snapshot_time = effective_query_time
        subgraph_data.tracker_instance_id = tracker.tracker_instance_id
        subgraph_data.committed_generation = tracker.committed_generation
        subgraph_data.last_committed_time = tracker.last_committed_time

        return CausalNeighborSubgraph(
            subgraph_data=subgraph_data,
            seed_node_dict=seed_node_dict,
            batch_size=topology.batch_size,
            query_time=effective_query_time,
            tracker_instance_id=tracker.tracker_instance_id,
            committed_generation=tracker.committed_generation,
            fanout=list(self.fanout),
            seed=topology.effective_seed,
        )


def count_subgraph_edges(subgraph: CausalNeighborSubgraph) -> int:
    """Count total directed edges across all relations in a CausalNeighborSubgraph."""
    data = subgraph.subgraph_data
    return sum(int(data[rel].edge_index.size(1)) for rel in data.edge_types)


def count_subgraph_nodes(subgraph: CausalNeighborSubgraph) -> int:
    """Count total nodes across USER and HOST types in a CausalNeighborSubgraph."""
    data = subgraph.subgraph_data
    return sum(int(data[ntype].node_id.numel()) for ntype in data.node_types)


def sample_subbatches_with_midpoint_split(
    items: Sequence[_T],
    sampler: HeteroNeighborSampler,
    build_seeds_fn: Callable[[Sequence[_T]], dict[str, torch.Tensor]],
    query_time: float,
    full_graph: HeteroData | SnapshotBundle | None = None,
    tracker: TemporalGraphTracker | None = None,
    provenance_context: SnapshotProvenanceContext | None = None,
    e_subbatch_target: int | None = 90_000,
    emergency_max_nodes: int | None = None,
    emergency_max_edges: int | None = None,
    chunk_index: int | None = None,
) -> Iterator[tuple[Sequence[_T], CausalNeighborSubgraph]]:
    """Deterministically sample causal neighborhoods, splitting oversized same-timestamp batches.

    Preserves uncapped per-relation fanout without silent neighbor truncation:
    - Assigns each same-timestamp chunk an independent deterministic RNG stream via
      `(stream_epoch, query_time, chunk_index, slice_lo, slice_hi)` (zero hash() dependence).
    - When total sampled edges exceed `e_subbatch_target` and `len(items) > 1`, splits
      deterministically using ordered midpoint halves `items[lo:mid]` followed by `items[mid:hi]`
      against the exact same pre-update graph state `G_<t`.
    - When `len(items) == 1` and emergency node/edge guards are exceeded, raises
      `SubgraphSizeLimitError` with explicit diagnostics rather than silently dropping neighbors.
    """
    if not items:
        return

    has_chunk_rng = hasattr(sampler, "resolve_chunk_index") and hasattr(
        sampler, "derive_slice_generator"
    )
    resolved_chunk_idx = (
        sampler.resolve_chunk_index(query_time, chunk_index) if has_chunk_rng else 0
    )

    sample_method_overridden = (
        "sample_causal_neighborhood" in getattr(sampler, "__dict__", {})
        or type(sampler).sample_causal_neighborhood
        is not HeteroNeighborSampler.sample_causal_neighborhood
    )
    use_compact_preflight = (
        full_graph is None
        and tracker is not None
        and getattr(tracker, "compact_mode", False)
        and not sample_method_overridden
        and hasattr(sampler, "_sample_topology_csr")
        and hasattr(sampler, "_materialize_subgraph_tensors")
    )

    def _split_slice(lo: int, hi: int) -> Iterator[tuple[Sequence[_T], CausalNeighborSubgraph]]:
        sub_items = items[lo:hi]
        seeds = build_seeds_fn(sub_items)
        if has_chunk_rng:
            slice_seed, slice_gen = sampler.derive_slice_generator(
                query_time=query_time,
                chunk_index=resolved_chunk_idx,
                slice_lo=lo,
                slice_hi=hi,
            )
        else:
            slice_seed = sampler.seed
            slice_gen = None

        slice_len = hi - lo

        if use_compact_preflight:
            assert tracker is not None
            early_abort = (
                int(e_subbatch_target)
                if (e_subbatch_target is not None and slice_len > 1)
                else None
            )
            topo = sampler._sample_topology_csr(
                tracker=tracker,
                seed_nodes=seeds,
                query_time=query_time,
                provenance_context=provenance_context,
                rng_generator=slice_gen,
                effective_seed=slice_seed if has_chunk_rng else None,
                early_abort_edges=early_abort,
            )
            total_edges = topo.total_edges
            total_nodes = topo.total_nodes

            exceeds_target = topo.aborted_early or (
                e_subbatch_target is not None and total_edges > e_subbatch_target
            )
            if exceeds_target and slice_len > 1:
                sampler.metrics.rejected_preflight_probes_count += 1
                sampler.metrics.subbatch_split_events += 1
                mid = lo + (slice_len // 2)
                yield from _split_slice(lo, mid)
                yield from _split_slice(mid, hi)
                return

            if slice_len == 1:
                edge_breach = (
                    emergency_max_edges is not None and total_edges > emergency_max_edges
                )
                node_breach = (
                    emergency_max_nodes is not None and total_nodes > emergency_max_nodes
                )
                if edge_breach or node_breach:
                    per_rel: dict[str, int] = {}
                    for rel_idx, (fwd_rel, rev_rel) in enumerate(_LOGICAL_REL_PAIRS):
                        cnt = len(topo.rel_edges_src[rel_idx])
                        per_rel[str(fwd_rel)] = cnt
                        per_rel[str(rev_rel)] = cnt
                    raise SubgraphSizeLimitError(
                        f"Single-event subgraph exceeded emergency ceiling at t={query_time}: "
                        f"total_edges={total_edges} (limit={emergency_max_edges}), "
                        f"total_nodes={total_nodes} (limit={emergency_max_nodes}), "
                        f"fanout={sampler.fanout}, per_relation_edges={per_rel}"
                    )

            subgraph = sampler._materialize_subgraph_tensors(tracker=tracker, topology=topo)
            yield (sub_items, subgraph)
            return

        if has_chunk_rng:
            subgraph = sampler.sample_causal_neighborhood(
                full_graph=full_graph,
                seed_nodes=seeds,
                query_time=query_time,
                provenance_context=provenance_context,
                tracker=tracker,
                rng_generator=slice_gen,
                effective_seed=slice_seed,
            )
        else:
            subgraph = sampler.sample_causal_neighborhood(
                full_graph=full_graph,
                seed_nodes=seeds,
                query_time=query_time,
                provenance_context=provenance_context,
                tracker=tracker,
            )

        total_edges = count_subgraph_edges(subgraph)
        total_nodes = count_subgraph_nodes(subgraph)

        exceeds_target = e_subbatch_target is not None and total_edges > e_subbatch_target
        if exceeds_target and slice_len > 1:
            sampler.metrics.subbatch_split_events += 1
            mid = lo + (slice_len // 2)
            yield from _split_slice(lo, mid)
            yield from _split_slice(mid, hi)
            return

        if slice_len == 1:
            edge_breach = (
                emergency_max_edges is not None and total_edges > emergency_max_edges
            )
            node_breach = (
                emergency_max_nodes is not None and total_nodes > emergency_max_nodes
            )
            if edge_breach or node_breach:
                per_rel_legacy = {
                    str(rel): int(subgraph.subgraph_data[rel].edge_index.size(1))
                    for rel in subgraph.subgraph_data.edge_types
                }
                raise SubgraphSizeLimitError(
                    f"Single-event subgraph exceeded emergency ceiling at t={query_time}: "
                    f"total_edges={total_edges} (limit={emergency_max_edges}), "
                    f"total_nodes={total_nodes} (limit={emergency_max_nodes}), "
                    f"fanout={sampler.fanout}, per_relation_edges={per_rel_legacy}"
                )

        yield (sub_items, subgraph)

    yield from _split_slice(0, len(items))
