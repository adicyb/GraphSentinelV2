"""As-of causal edge attribute history tracker.

Implements the Revision 3 As-Of Query Invariant:
- Every edge attribute used to score event e_t must be computed exclusively
  from occurrences with timestamps strictly earlier than t (t' < t).
- Recurrence counts, last-seen timestamps, and interval statistics are
  reconstructed or queried strictly as-of the event timestamp t.
- Chunk-end or final aggregated edge attributes must never be reused to
  score earlier events.
- Historical occurrences strictly before t remain visible in G_<t.
- An edge's historical state is never removed merely because the current
  event repeats it.
- Applies to all typed relations: R1, R2, R3.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterator
from typing import Any, Final

import numpy as np

from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    FORWARD_RELATIONS,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
    REVERSE_RELATION_MAP,
)

COLD_START_ATTRIBUTES: Final[tuple[int, float, float, float]] = (0, -1.0, -1.0, 0.0)
_PAIR_MASK: Final[int] = (1 << 32) - 1
_INITIAL_EDGE_CAPACITY: Final[int] = 1024

_REV_TO_FWD: Final[dict[tuple[str, str, str], tuple[str, str, str]]] = {
    rev: fwd for fwd, rev in REVERSE_RELATION_MAP.items()
}


def _pack_pair(src_id: int, dst_id: int) -> int | tuple[int, int]:
    """Pack non-negative 32-bit node IDs into a single 64-bit integer key."""
    if 0 <= src_id <= _PAIR_MASK and 0 <= dst_id <= _PAIR_MASK:
        return (src_id << 32) | dst_id
    return (src_id, dst_id)


_EMPTY_INDPTR = np.zeros(1, dtype=np.int64)
_EMPTY_NBR = np.empty(0, dtype=np.uint32)
_EMPTY_SLOT = np.empty(0, dtype=np.int32)
_INITIAL_TAIL_NODE_CAP = 128
_INITIAL_TAIL_EDGE_CAP = 256
DEFAULT_SEAL_THRESHOLD: Final[int] = 4096


class _SegmentedCSRRelation:
    """Three-segment CSR + Forward-Star adjacency store for a single directed relation.

    Tier 1: Immutable compacted CSR slab (base_indptr: int64, base_nbr: uint32, base_slot: int32).
    Tier 2A: Periodic sealed immutable delta CSR (sealed_indptr: int64, sealed_nbr: uint32,
             sealed_slot: int32), sealed atomically every M delta edges in insertion order.
    Tier 2B: Incremental append-only Forward-Star Delta SoA (head, tail, deg, nbr, src, slot, next)
             with committed_tail_len watermark and LIFO undo stack for O(1) append and rollback.
    """

    __slots__ = (
        "_undo_stack",
        "base_indptr",
        "base_nbr",
        "base_slot",
        "committed_tail_len",
        "sealed_count",
        "sealed_indptr",
        "sealed_nbr",
        "sealed_slot",
        "tail_deg",
        "tail_edge_cap",
        "tail_head",
        "tail_len",
        "tail_nbr",
        "tail_next",
        "tail_node_cap",
        "tail_slot",
        "tail_src",
        "tail_tail",
    )

    def __init__(self) -> None:
        # Tier 1: compacted immutable CSR
        self.base_indptr: np.ndarray = np.zeros(1, dtype=np.int64)
        self.base_nbr: np.ndarray = np.empty(0, dtype=np.uint32)
        self.base_slot: np.ndarray = np.empty(0, dtype=np.int32)

        # Tier 2A: periodic sealed delta CSR (insertion-ordered per node)
        self.sealed_indptr: np.ndarray = _EMPTY_INDPTR
        self.sealed_nbr: np.ndarray = _EMPTY_NBR
        self.sealed_slot: np.ndarray = _EMPTY_SLOT
        self.sealed_count: int = 0

        # Tier 2B: incremental Forward-Star SoA tail
        self.tail_node_cap: int = _INITIAL_TAIL_NODE_CAP
        self.tail_head: np.ndarray = np.full(self.tail_node_cap, -1, dtype=np.int32)
        self.tail_tail: np.ndarray = np.full(self.tail_node_cap, -1, dtype=np.int32)
        self.tail_deg: np.ndarray = np.zeros(self.tail_node_cap, dtype=np.int32)

        self.tail_edge_cap: int = _INITIAL_TAIL_EDGE_CAP
        self.tail_src: np.ndarray = np.empty(self.tail_edge_cap, dtype=np.int32)
        self.tail_nbr: np.ndarray = np.empty(self.tail_edge_cap, dtype=np.uint32)
        self.tail_slot: np.ndarray = np.empty(self.tail_edge_cap, dtype=np.int32)
        self.tail_next: np.ndarray = np.full(self.tail_edge_cap, -1, dtype=np.int32)

        self.tail_len: int = 0
        self.committed_tail_len: int = 0
        self._undo_stack: list[tuple[int, int, int, int, int, int]] = []

    @property
    def delta_count(self) -> int:
        """Total committed Tier 2 delta edges across Tier 2A sealed CSR + Tier 2B tail."""
        return self.sealed_count + self.committed_tail_len

    def _ensure_tail_node_cap(self, src_id: int) -> None:
        if src_id < self.tail_node_cap:
            return
        old_cap = self.tail_node_cap
        new_cap = max(old_cap * 2, src_id + 128)
        new_head = np.full(new_cap, -1, dtype=np.int32)
        new_head[:old_cap] = self.tail_head
        new_tail = np.full(new_cap, -1, dtype=np.int32)
        new_tail[:old_cap] = self.tail_tail
        new_deg = np.zeros(new_cap, dtype=np.int32)
        new_deg[:old_cap] = self.tail_deg
        self.tail_head = new_head
        self.tail_tail = new_tail
        self.tail_deg = new_deg
        self.tail_node_cap = new_cap

    def _ensure_tail_edge_cap(self, needed: int) -> None:
        if needed <= self.tail_edge_cap:
            return
        old_cap = self.tail_edge_cap
        new_cap = max(old_cap * 2, needed + 256)
        new_src = np.empty(new_cap, dtype=np.int32)
        new_src[: self.tail_len] = self.tail_src[: self.tail_len]
        new_nbr = np.empty(new_cap, dtype=np.uint32)
        new_nbr[: self.tail_len] = self.tail_nbr[: self.tail_len]
        new_slot = np.empty(new_cap, dtype=np.int32)
        new_slot[: self.tail_len] = self.tail_slot[: self.tail_len]
        new_next = np.full(new_cap, -1, dtype=np.int32)
        new_next[: self.tail_len] = self.tail_next[: self.tail_len]
        self.tail_src = new_src
        self.tail_nbr = new_nbr
        self.tail_slot = new_slot
        self.tail_next = new_next
        self.tail_edge_cap = new_cap

    def append_delta(
        self, src_id: int, dst_id: int, slot: int, *, in_transaction: bool = False
    ) -> None:
        """Append edge to Tier 2B Forward-Star SoA in O(1) amortized time."""
        self._ensure_tail_node_cap(src_id)
        e = self.tail_len
        self._ensure_tail_edge_cap(e + 1)

        prev_head = int(self.tail_head[src_id])
        prev_tail = int(self.tail_tail[src_id])
        if in_transaction:
            self._undo_stack.append((src_id, prev_head, prev_tail, e, dst_id, slot))

        self.tail_src[e] = src_id
        self.tail_nbr[e] = dst_id
        self.tail_slot[e] = slot
        self.tail_next[e] = -1

        if prev_head < 0:
            self.tail_head[src_id] = e
        else:
            self.tail_next[prev_tail] = e
        self.tail_tail[src_id] = e
        self.tail_deg[src_id] += 1
        self.tail_len = e + 1
        if not in_transaction:
            self.committed_tail_len = self.tail_len

    def commit_tail(self) -> None:
        """Publish staged Tier 2B edges atomically and clear transaction undo journal."""
        self.committed_tail_len = self.tail_len
        self._undo_stack.clear()

    def clear_tail(self) -> None:
        """Reset Tier 2B tail structures in-place without freeing reusable capacity."""
        if self.tail_len > 0:
            self.tail_head.fill(-1)
            self.tail_tail.fill(-1)
            self.tail_deg.fill(0)
            self.tail_next[: self.tail_len].fill(-1)
            self.tail_len = 0
            self.committed_tail_len = 0
        self._undo_stack.clear()

    def undo_delta(self, src_id: int, dst_id: int, slot: int) -> None:
        """Remove a Tier 2B entry in O(1) on LIFO transaction rollback (with chain fallback)."""
        if self.tail_len <= 0:
            return
        if self._undo_stack:
            u, p_head, p_tail, e_idx, exp_dst, exp_slot = self._undo_stack[-1]
            if (
                u == src_id
                and e_idx == self.tail_len - 1
                and exp_dst == dst_id
                and exp_slot == slot
            ):
                self._undo_stack.pop()
                self.tail_head[u] = p_head
                self.tail_tail[u] = p_tail
                self.tail_deg[u] -= 1
                self.tail_next[e_idx] = -1
                if p_tail >= 0:
                    self.tail_next[p_tail] = -1
                self.tail_len = e_idx
                if self.committed_tail_len > e_idx:
                    self.committed_tail_len = e_idx
                return

        # Fallback path for direct non-transaction or out-of-order removals
        if src_id < 0 or src_id >= self.tail_node_cap:
            return
        prev = -1
        curr = int(self.tail_head[src_id])
        target_prev = -1
        target_idx = -1
        last_idx = -1
        while curr >= 0:
            if int(self.tail_nbr[curr]) == dst_id and int(self.tail_slot[curr]) == slot:
                target_prev = prev
                target_idx = curr
            last_idx = curr
            prev = curr
            curr = int(self.tail_next[curr])
        if target_idx < 0:
            return
        nxt = int(self.tail_next[target_idx])
        if target_prev < 0:
            self.tail_head[src_id] = nxt
        else:
            self.tail_next[target_prev] = nxt
        if last_idx == target_idx:
            self.tail_tail[src_id] = target_prev
        self.tail_next[target_idx] = -1
        self.tail_deg[src_id] -= 1
        if target_idx == self.tail_len - 1:
            self.tail_len -= 1
            if self.committed_tail_len > self.tail_len:
                self.committed_tail_len = self.tail_len

    def committed_tail_degree(self, src_id: int) -> int:
        """Return committed Tier 2B degree for src_id safely even during active transactions."""
        if src_id < 0 or src_id >= self.tail_node_cap or self.committed_tail_len <= 0:
            return 0
        if self.committed_tail_len == self.tail_len:
            return int(self.tail_deg[src_id])
        cnt = 0
        e = int(self.tail_head[src_id])
        limit = self.committed_tail_len
        while 0 <= e < limit:
            cnt += 1
            e = int(self.tail_next[e])
        return cnt

    def get_committed_node_delta(self, src_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return concatenated committed Tier 2A + Tier 2B (nbr, slot) arrays for src_id."""
        if src_id < 0:
            return _EMPTY_NBR, _EMPTY_SLOT

        if self.sealed_count > 0 and src_id < len(self.sealed_indptr) - 1:
            ss = int(self.sealed_indptr[src_id])
            se = int(self.sealed_indptr[src_id + 1])
            s_nbr = self.sealed_nbr[ss:se]
            s_slot = self.sealed_slot[ss:se]
        else:
            s_nbr = _EMPTY_NBR
            s_slot = _EMPTY_SLOT

        t_deg = self.committed_tail_degree(src_id)
        if t_deg <= 0:
            return s_nbr, s_slot

        t_nbr = np.empty(t_deg, dtype=np.uint32)
        t_slot = np.empty(t_deg, dtype=np.int32)
        e = int(self.tail_head[src_id])
        limit = self.committed_tail_len
        i = 0
        while 0 <= e < limit and i < t_deg:
            t_nbr[i] = self.tail_nbr[e]
            t_slot[i] = self.tail_slot[e]
            e = int(self.tail_next[e])
            i += 1
        if i < t_deg:
            t_nbr = t_nbr[:i]
            t_slot = t_slot[:i]

        if s_nbr.size == 0:
            return t_nbr, t_slot
        return np.concatenate((s_nbr, t_nbr)), np.concatenate((s_slot, t_slot))

    @property
    def delta_nbrs(self) -> dict[int, list[int]]:
        """Reconstruct committed Tier 2 neighbor mapping for inspection/test compatibility."""
        out: dict[int, list[int]] = {}
        if self.sealed_count > 0:
            s_ind = self.sealed_indptr
            for u in range(len(s_ind) - 1):
                s = int(s_ind[u])
                e = int(s_ind[u + 1])
                if e > s:
                    out[u] = [int(x) for x in self.sealed_nbr[s:e].tolist()]
        if self.committed_tail_len > 0:
            for e in range(self.committed_tail_len):
                u = int(self.tail_src[e])
                out.setdefault(u, []).append(int(self.tail_nbr[e]))
        return out

    @property
    def delta_slots(self) -> dict[int, list[int]]:
        """Reconstruct committed Tier 2 forward-slot mapping for inspection/test compatibility."""
        out: dict[int, list[int]] = {}
        if self.sealed_count > 0:
            s_ind = self.sealed_indptr
            for u in range(len(s_ind) - 1):
                s = int(s_ind[u])
                e = int(s_ind[u + 1])
                if e > s:
                    out[u] = [int(x) for x in self.sealed_slot[s:e].tolist()]
        if self.committed_tail_len > 0:
            for e in range(self.committed_tail_len):
                u = int(self.tail_src[e])
                out.setdefault(u, []).append(int(self.tail_slot[e]))
        return out


class _CompactRelationStore:
    """Structure-of-arrays storage for one forward relation (count, first_seen, last_seen)."""

    __slots__ = (
        "capacity",
        "count",
        "dst_id",
        "first_seen",
        "last_seen",
        "pair_to_slot",
        "size",
        "src_id",
    )

    def __init__(self, initial_capacity: int = _INITIAL_EDGE_CAPACITY) -> None:
        self.capacity = int(initial_capacity)
        self.size = 0
        self.src_id = np.empty(self.capacity, dtype=np.uint32)
        self.dst_id = np.empty(self.capacity, dtype=np.uint32)
        self.count = np.empty(self.capacity, dtype=np.int32)
        self.first_seen = np.empty(self.capacity, dtype=np.float64)
        self.last_seen = np.empty(self.capacity, dtype=np.float64)
        self.pair_to_slot: dict[int | tuple[int, int], int] = {}

    def _grow(self) -> None:
        new_cap = max(self.capacity * 2, self.capacity + 1024)
        for attr_name in ("src_id", "dst_id", "count", "first_seen", "last_seen"):
            old_arr = getattr(self, attr_name)
            new_arr = np.empty(new_cap, dtype=old_arr.dtype)
            new_arr[: self.size] = old_arr[: self.size]
            setattr(self, attr_name, new_arr)
        self.capacity = new_cap

    def record(self, src_id: int, dst_id: int, t: float) -> tuple[bool, int, int, float, float]:
        key = _pack_pair(src_id, dst_id)
        slot = self.pair_to_slot.get(key)
        if slot is None:
            if self.size >= self.capacity:
                self._grow()
            slot = self.size
            self.size += 1
            self.pair_to_slot[key] = slot
            self.src_id[slot] = src_id
            self.dst_id[slot] = dst_id
            self.count[slot] = 1
            self.first_seen[slot] = t
            self.last_seen[slot] = t
            return (True, slot, 0, -1.0, -1.0)

        prev_c = int(self.count[slot])
        prev_f = float(self.first_seen[slot])
        prev_l = float(self.last_seen[slot])
        if t < prev_l:
            raise ValueError(
                f"Chronological monotonicity violated: attempted to record event at "
                f"t={t} after latest recorded t={prev_l} on edge {(src_id, dst_id)}."
            )
        self.count[slot] = prev_c + 1
        self.last_seen[slot] = t
        return (False, slot, prev_c, prev_f, prev_l)

    def to_state_dict(self) -> dict[str, Any]:
        s = self.size
        return {
            "size": s,
            "src_id": self.src_id[:s].copy(),
            "dst_id": self.dst_id[:s].copy(),
            "count": self.count[:s].copy(),
            "first_seen": self.first_seen[:s].copy(),
            "last_seen": self.last_seen[:s].copy(),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> _CompactRelationStore:
        s = int(data["size"])
        cap = max(s, _INITIAL_EDGE_CAPACITY)
        store = cls(initial_capacity=cap)
        store.size = s
        if s > 0:
            store.src_id[:s] = data["src_id"]
            store.dst_id[:s] = data["dst_id"]
            store.count[:s] = data["count"]
            store.first_seen[:s] = data["first_seen"]
            store.last_seen[:s] = data["last_seen"]
            srcs = store.src_id[:s].tolist()
            dsts = store.dst_id[:s].tolist()
            store.pair_to_slot = {
                _pack_pair(srcs[i], dsts[i]): i for i in range(s)
            }
        return store


class AsOfEdgeHistory:
    """Maintains chronological occurrence history for directed entity pairs.

    Enforces as-of query causality: any query at timestamp t accesses only
    occurrences timestamped strictly earlier than t (t' < t).

    Supports two backends:
    - compact_monotonic=False (default): exact per-occurrence timestamp lists enabling
      arbitrary retroactive queries t' <= max_recorded_time in legacy tests.
    - compact_monotonic=True: dense structure-of-arrays (count, first_seen, last_seen)
      plus Two-Tier Segmented CSR adjacency (Tier 1 compacted CSR + Tier 2 append deltas)
      with atomic 6-relation compaction and O(1) indexed accessors.
    """

    def __init__(self, compact_monotonic: bool = False) -> None:
        self.compact_monotonic = bool(compact_monotonic)
        self._max_recorded_time: float = -1.0
        self._in_transaction: bool = False
        self._compaction_count: int = 0
        self._seal_count: int = 0

        self._csr: dict[tuple[str, str, str], _SegmentedCSRRelation] = (
            {rel: _SegmentedCSRRelation() for rel in ALL_RELATIONS}
            if self.compact_monotonic
            else {}
        )

        if self.compact_monotonic:
            self._stores: dict[tuple[str, str, str], _CompactRelationStore] = {
                REL_R1: _CompactRelationStore(),
                REL_R2: _CompactRelationStore(),
                REL_R3: _CompactRelationStore(),
            }
            self._history: dict[
                tuple[str, str, str], dict[tuple[int, int], list[float]]
            ] = {}
        else:
            self._stores = {}
            self._history = {
                REL_R1: {},
                REL_R2: {},
                REL_R3: {},
            }

    @property
    def has_compact_stores(self) -> bool:
        """Whether this history uses compact array-backed monotonic storage."""
        return self.compact_monotonic

    @property
    def in_transaction(self) -> bool:
        """Whether an uncommitted timestamp transaction is currently active."""
        return self._in_transaction

    @property
    def compaction_count(self) -> int:
        """Total number of completed atomic multi-relation compactions."""
        return self._compaction_count

    @property
    def seal_count(self) -> int:
        """Total number of completed atomic Tier 2A sealing operations."""
        return self._seal_count

    def begin_transaction(self) -> None:
        """Mark the start of an active commit transaction (compaction/sealing prohibited)."""
        self._in_transaction = True

    def commit_transaction(self) -> None:
        """Publish all uncommitted Tier 2B tail entries across all 6 relations atomically."""
        if self.compact_monotonic:
            for view in self._csr.values():
                view.commit_tail()

    def end_transaction(self) -> None:
        """Mark completion/rollback of the active commit transaction."""
        self._in_transaction = False

    def get_forward_store(self, rel: tuple[str, str, str]) -> tuple[_CompactRelationStore, bool]:
        """Return (forward_store, is_reverse) for any relation in ALL_RELATIONS."""
        if rel in self._stores:
            return self._stores[rel], False
        fwd_rel = _REV_TO_FWD.get(rel)
        if fwd_rel is not None and fwd_rel in self._stores:
            return self._stores[fwd_rel], True
        raise KeyError(f"Unknown relation '{rel}'. Expected one of {ALL_RELATIONS}")

    def get_neighbor_degree(self, rel: tuple[str, str, str], node_id: int) -> int:
        """Return total committed degree across Tier 1, Tier 2A sealed CSR, and Tier 2B tail."""
        if self.compact_monotonic:
            view = self._csr.get(rel)
            if view is None:
                raise KeyError(f"Unknown relation '{rel}'. Expected one of {ALL_RELATIONS}")
            if node_id < 0:
                return 0
            indptr = view.base_indptr
            d_base = (
                int(indptr[node_id + 1] - indptr[node_id])
                if node_id < len(indptr) - 1
                else 0
            )
            s_ind = view.sealed_indptr
            d_sealed = (
                int(s_ind[node_id + 1] - s_ind[node_id])
                if view.sealed_count > 0 and node_id < len(s_ind) - 1
                else 0
            )
            return d_base + d_sealed + view.committed_tail_degree(node_id)

        fwd_rel, is_rev = (rel, False) if rel in self._history else (_REV_TO_FWD.get(rel), True)
        if fwd_rel is None or fwd_rel not in self._history:
            raise KeyError(f"Unknown relation '{rel}'. Expected one of {ALL_RELATIONS}")
        pdict = self._history[fwd_rel]
        if not is_rev:
            return sum(1 for u, _ in pdict if u == node_id)
        return sum(1 for _, v in pdict if v == node_id)

    def get_neighbor_slices(
        self,
        rel: tuple[str, str, str],
        node_id: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
        """Return Tier 1 CSR slices and committed Tier 2 (2A + 2B) lists for `(rel, node_id)`."""
        if not self.compact_monotonic:
            raise RuntimeError("get_neighbor_slices requires compact_monotonic=True.")
        view = self._csr.get(rel)
        if view is None:
            raise KeyError(f"Unknown relation '{rel}'. Expected one of {ALL_RELATIONS}")
        indptr = view.base_indptr
        if 0 <= node_id < len(indptr) - 1:
            start = int(indptr[node_id])
            end = int(indptr[node_id + 1])
            b_nbr = view.base_nbr[start:end]
            b_slot = view.base_slot[start:end]
        else:
            b_nbr = _EMPTY_NBR
            b_slot = _EMPTY_SLOT
        d_nbr_arr, d_slot_arr = view.get_committed_node_delta(node_id)
        return b_nbr, b_slot, d_nbr_arr.tolist(), d_slot_arr.tolist()

    def get_csr_relation_buffers(
        self,
    ) -> tuple[
        list[tuple[Any, ...]],
        list[tuple[np.ndarray, int]],
    ]:
        """Return O(1) Tier 1, Tier 2A sealed CSR, and Tier 2B Forward-Star buffers for C++."""
        if not self.compact_monotonic:
            raise RuntimeError("get_csr_relation_buffers requires compact_monotonic=True.")
        rel_buffers: list[tuple[Any, ...]] = []
        in_tx = self._in_transaction
        for rel in ALL_RELATIONS:
            view = self._csr[rel]
            t_deg = view.tail_deg
            if in_tx and view.committed_tail_len < view.tail_len:
                # Recompute committed degree per node safely if a caller inspects mid-tx
                t_deg = np.zeros(view.tail_node_cap, dtype=np.int32)
                if view.committed_tail_len > 0:
                    np.add.at(t_deg, view.tail_src[: view.committed_tail_len], 1)
            rel_buffers.append(
                (
                    view.base_indptr,
                    view.base_nbr,
                    view.base_slot,
                    view.sealed_indptr,
                    view.sealed_nbr,
                    view.sealed_slot,
                    1 if view.sealed_count > 0 else 0,
                    view.tail_head,
                    t_deg,
                    view.tail_nbr,
                    view.tail_slot,
                    view.tail_next,
                    int(view.committed_tail_len),
                    1 if view.committed_tail_len > 0 else 0,
                )
            )
        store_buffers = [
            (self._stores[fwd_rel].last_seen, int(self._stores[fwd_rel].size))
            for fwd_rel in FORWARD_RELATIONS
        ]
        return rel_buffers, store_buffers

    def iter_neighbor_ids(self, rel: tuple[str, str, str], node_id: int) -> Iterator[int]:
        """Iterate committed neighbor node IDs across Tier 1 CSR + Tier 2A + Tier 2B."""
        if self.compact_monotonic:
            b_nbr, _, d_nbr, _ = self.get_neighbor_slices(rel, node_id)
            if len(b_nbr) > 0:
                for v in b_nbr.tolist():
                    yield int(v)
            if d_nbr:
                for v in d_nbr:
                    yield int(v)
            return

        fwd_rel, is_rev = (rel, False) if rel in self._history else (_REV_TO_FWD.get(rel), True)
        if fwd_rel is None or fwd_rel not in self._history:
            raise KeyError(f"Unknown relation '{rel}'. Expected one of {ALL_RELATIONS}")
        for src_i, dst_i in self._history[fwd_rel]:
            if not is_rev and src_i == node_id:
                yield dst_i
            elif is_rev and dst_i == node_id:
                yield src_i

    def iter_neighbor_entries(
        self, rel: tuple[str, str, str], node_id: int
    ) -> Iterator[tuple[int, int]]:
        """Iterate `(neighbor_id, forward_slot)` across Tier 1 CSR + Tier 2A + Tier 2B."""
        b_nbr, b_slot, d_nbr, d_slot = self.get_neighbor_slices(rel, node_id)
        if len(b_nbr) > 0:
            for v, s in zip(b_nbr.tolist(), b_slot.tolist(), strict=True):
                yield int(v), int(s)
        if d_nbr:
            for v, s in zip(d_nbr, d_slot, strict=True):
                yield int(v), int(s)

    def get_csr_stats(self) -> dict[str, Any]:
        """Return compact Segmented CSR telemetry across all 6 relations."""
        if not self.compact_monotonic:
            return {
                "compact_monotonic": False,
                "total_base_edges": 0,
                "total_sealed_edges": 0,
                "total_tail_edges": 0,
                "total_delta_edges": 0,
                "compaction_count": 0,
                "seal_count": 0,
            }
        per_rel = {
            str(rel): {
                "base_edges": int(len(view.base_nbr)),
                "sealed_edges": int(view.sealed_count),
                "tail_edges": int(view.committed_tail_len),
                "delta_edges": int(view.delta_count),
                "indptr_nodes": max(0, int(len(view.base_indptr)) - 1),
            }
            for rel, view in self._csr.items()
        }
        return {
            "compact_monotonic": True,
            "total_base_edges": sum(len(view.base_nbr) for view in self._csr.values()),
            "total_sealed_edges": sum(view.sealed_count for view in self._csr.values()),
            "total_tail_edges": sum(view.committed_tail_len for view in self._csr.values()),
            "total_delta_edges": sum(view.delta_count for view in self._csr.values()),
            "compaction_count": self._compaction_count,
            "seal_count": self._seal_count,
            "per_relation": per_rel,
        }

    def has_pair(self, relation: tuple[str, str, str], src_id: int, dst_id: int) -> bool:
        """Return True if forward pair (src_id, dst_id) has been recorded in relation."""
        if self.compact_monotonic:
            store = self._stores.get(relation)
            if store is None:
                raise KeyError(
                    f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
                )
            return _pack_pair(src_id, dst_id) in store.pair_to_slot
        pair_dict = self._history.get(relation)
        if pair_dict is None:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
            )
        return (src_id, dst_id) in pair_dict

    def record_occurrence_compact(
        self,
        relation: tuple[str, str, str],
        src_id: int,
        dst_id: int,
        t: float,
    ) -> tuple[bool, int, int, float, float]:
        """Record occurrence in compact monotonic mode into store & Tier 2B tail buffers."""
        store = self._stores.get(relation)
        if store is None:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
            )
        is_new, slot, prev_c, prev_f, prev_l = store.record(src_id, dst_id, t)
        if is_new:
            rev_rel = REVERSE_RELATION_MAP[relation]
            self._csr[relation].append_delta(
                src_id, dst_id, slot, in_transaction=self._in_transaction
            )
            self._csr[rev_rel].append_delta(
                dst_id, src_id, slot, in_transaction=self._in_transaction
            )
        if t > self._max_recorded_time:
            self._max_recorded_time = t
        return (is_new, slot, prev_c, prev_f, prev_l)

    def rollback_compact_occurrence(
        self,
        relation: tuple[str, str, str],
        src_id: int,
        dst_id: int,
        slot: int,
        is_new: bool,
        prev_count: int,
        prev_first: float,
        prev_last: float,
    ) -> None:
        """Undo a single slot mutation during atomic rollback (LIFO order for O(1) tail undo)."""
        store = self._stores[relation]
        if is_new:
            rev_rel = REVERSE_RELATION_MAP[relation]
            self._csr[relation].undo_delta(src_id, dst_id, slot)
            self._csr[rev_rel].undo_delta(dst_id, src_id, slot)

            store.pair_to_slot.pop(_pack_pair(src_id, dst_id), None)
            if slot == store.size - 1:
                store.size -= 1
            else:
                store.count[slot] = 0
                store.first_seen[slot] = -1.0
                store.last_seen[slot] = -1.0
        else:
            store.count[slot] = prev_count
            store.first_seen[slot] = prev_first
            store.last_seen[slot] = prev_last

    @staticmethod
    def _build_sealed_csr_for_relation(
        view: _SegmentedCSRRelation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge Tier 2A sealed CSR and committed Tier 2B tail into insertion-ordered CSR."""
        t_len = int(view.committed_tail_len)
        s_len = int(view.sealed_count)
        if t_len == 0:
            return (view.sealed_indptr, view.sealed_nbr, view.sealed_slot)

        t_src = view.tail_src[:t_len].astype(np.int64)
        t_nbr = view.tail_nbr[:t_len]
        t_slot = view.tail_slot[:t_len]
        max_tail_u = int(t_src.max())

        if s_len == 0:
            num_nodes = max_tail_u + 1
            order = np.lexsort((np.arange(t_len, dtype=np.int64), t_src))
            sorted_src = t_src[order]
            new_nbr = np.ascontiguousarray(t_nbr[order], dtype=np.uint32)
            new_slot = np.ascontiguousarray(t_slot[order], dtype=np.int32)
        else:
            s_ind = view.sealed_indptr
            n_s = max(0, int(len(s_ind)) - 1)
            num_nodes = max(n_s, max_tail_u + 1)
            s_counts = np.diff(s_ind)
            s_src = np.repeat(np.arange(n_s, dtype=np.int64), s_counts)

            all_src = np.concatenate((s_src, t_src))
            all_nbr = np.concatenate((view.sealed_nbr, t_nbr))
            all_slot = np.concatenate((view.sealed_slot, t_slot))
            seq_order = np.arange(all_src.size, dtype=np.int64)

            order = np.lexsort((seq_order, all_src))
            sorted_src = all_src[order]
            new_nbr = np.ascontiguousarray(all_nbr[order], dtype=np.uint32)
            new_slot = np.ascontiguousarray(all_slot[order], dtype=np.int32)

        counts = np.bincount(sorted_src, minlength=num_nodes)
        new_indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, dtype=np.int64, out=new_indptr[1:])
        return new_indptr, new_nbr, new_slot

    @staticmethod
    def _build_compacted_csr_for_relation(
        view: _SegmentedCSRRelation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge Tier 1 base CSR, Tier 2A sealed CSR, and Tier 2B tail into sorted arrays."""
        old_indptr = view.base_indptr
        old_nbr = view.base_nbr
        old_slot = view.base_slot
        n_old = max(0, int(len(old_indptr)) - 1)
        e_base = int(len(old_nbr))
        e_sealed = int(view.sealed_count)
        e_tail = int(view.committed_tail_len)
        e_delta = e_sealed + e_tail
        e_total = e_base + e_delta

        if e_total == 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.int32),
            )
        if e_delta == 0:
            return (old_indptr, old_nbr, old_slot)

        max_node = n_old - 1
        src_parts: list[np.ndarray] = []
        nbr_parts: list[np.ndarray] = []
        slot_parts: list[np.ndarray] = []

        if e_base > 0:
            base_counts = np.diff(old_indptr)
            src_parts.append(np.repeat(np.arange(n_old, dtype=np.int64), base_counts))
            nbr_parts.append(old_nbr)
            slot_parts.append(old_slot)

        if e_sealed > 0:
            s_ind = view.sealed_indptr
            n_s = max(0, int(len(s_ind)) - 1)
            max_node = max(max_node, n_s - 1)
            s_counts = np.diff(s_ind)
            src_parts.append(np.repeat(np.arange(n_s, dtype=np.int64), s_counts))
            nbr_parts.append(view.sealed_nbr)
            slot_parts.append(view.sealed_slot)

        if e_tail > 0:
            t_src = view.tail_src[:e_tail].astype(np.int64)
            max_node = max(max_node, int(t_src.max()))
            src_parts.append(t_src)
            nbr_parts.append(view.tail_nbr[:e_tail])
            slot_parts.append(view.tail_slot[:e_tail])

        num_nodes = max_node + 1
        all_src = src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        all_nbr = nbr_parts[0] if len(nbr_parts) == 1 else np.concatenate(nbr_parts)
        all_slot = slot_parts[0] if len(slot_parts) == 1 else np.concatenate(slot_parts)

        order = np.lexsort((all_slot, all_nbr, all_src))
        sorted_src = all_src[order]
        new_nbr = np.ascontiguousarray(all_nbr[order], dtype=np.uint32)
        new_slot = np.ascontiguousarray(all_slot[order], dtype=np.int32)

        counts = np.bincount(sorted_src, minlength=num_nodes)
        new_indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, dtype=np.int64, out=new_indptr[1:])
        return new_indptr, new_nbr, new_slot

    @staticmethod
    def _build_csr_from_store(
        store: _CompactRelationStore,
        *,
        reverse: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build fresh Tier 1 CSR slab directly from a forward _CompactRelationStore."""
        s = int(store.size)
        if s == 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.int32),
            )
        valid_mask = store.count[:s] > 0
        valid_slots = np.nonzero(valid_mask)[0].astype(np.int32)
        if valid_slots.size == 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.int32),
            )
        if reverse:
            srcs = store.dst_id[valid_slots].astype(np.int64)
            nbrs = store.src_id[valid_slots].astype(np.uint32)
        else:
            srcs = store.src_id[valid_slots].astype(np.int64)
            nbrs = store.dst_id[valid_slots].astype(np.uint32)

        num_nodes = int(srcs.max()) + 1
        order = np.lexsort((valid_slots, nbrs, srcs))
        sorted_src = srcs[order]
        new_nbr = np.ascontiguousarray(nbrs[order], dtype=np.uint32)
        new_slot = np.ascontiguousarray(valid_slots[order], dtype=np.int32)

        counts = np.bincount(sorted_src, minlength=num_nodes)
        new_indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, dtype=np.int64, out=new_indptr[1:])
        return new_indptr, new_nbr, new_slot

    @staticmethod
    def _validate_staged_csr_bundle(
        staged: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
        expected_counts: dict[tuple[str, str, str], int],
    ) -> None:
        """Validate all 6 staged CSR replacements before publishing any live reference."""
        if set(staged.keys()) != set(ALL_RELATIONS):
            raise RuntimeError("Compacted CSR bundle missing one or more required relations.")

        for rel in ALL_RELATIONS:
            indptr, nbr, slot = staged[rel]
            if indptr.dtype != np.int64 or indptr.ndim != 1 or indptr.size < 1:
                raise RuntimeError(f"Invalid indptr array in staged CSR for {rel}.")
            if int(indptr[0]) != 0 or bool(np.any(indptr[1:] < indptr[:-1])):
                raise RuntimeError(f"Non-monotonic indptr in staged CSR for {rel}.")
            if nbr.dtype != np.uint32 or nbr.ndim != 1:
                raise RuntimeError(f"Invalid nbr array in staged CSR for {rel}.")
            if slot.dtype != np.int32 or slot.ndim != 1:
                raise RuntimeError(f"Invalid slot array in staged CSR for {rel}.")
            exp_edges = expected_counts[rel]
            if int(indptr[-1]) != exp_edges or nbr.size != exp_edges or slot.size != exp_edges:
                raise RuntimeError(
                    f"Edge count mismatch in staged CSR for {rel}: expected {exp_edges}, "
                    f"got indptr[-1]={int(indptr[-1])}, nbr={nbr.size}, slot={slot.size}."
                )

        for fwd_rel, rev_rel in REVERSE_RELATION_MAP.items():
            if staged[fwd_rel][1].size != staged[rev_rel][1].size:
                raise RuntimeError(
                    f"Forward/reverse CSR edge parity mismatch between {fwd_rel} and {rev_rel}."
                )

    def seal_deltas(self) -> int:
        """Atomically seal committed Tier 2B tail into Tier 2A CSR across all 6 relations."""
        if not self.compact_monotonic:
            return 0
        if self._in_transaction:
            raise RuntimeError(
                "Cannot seal AsOfEdgeHistory while a staged timestamp transaction is active."
            )

        total_tail = sum(view.committed_tail_len for view in self._csr.values())
        if total_tail == 0:
            return 0

        expected_counts = {
            rel: int(view.sealed_count) + int(view.committed_tail_len)
            for rel, view in self._csr.items()
        }
        staged: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for rel in ALL_RELATIONS:
            staged[rel] = self._build_sealed_csr_for_relation(self._csr[rel])

        self._validate_staged_csr_bundle(staged, expected_counts)

        # Atomic publication: swap all 6 Tier 2A CSRs and clear Tier 2B tails only after validation.
        for rel in ALL_RELATIONS:
            new_indptr, new_nbr, new_slot = staged[rel]
            view = self._csr[rel]
            view.sealed_indptr = new_indptr
            view.sealed_nbr = new_nbr
            view.sealed_slot = new_slot
            view.sealed_count = int(new_nbr.size)
            view.clear_tail()

        self._seal_count += 1
        return total_tail

    def maybe_seal(self, seal_threshold: int | None = None) -> bool:
        """Run atomic Tier 2A sealing if committed Tier 2B tail edges reach seal_threshold."""
        if not self.compact_monotonic or self._in_transaction:
            return False
        total_tail = sum(view.committed_tail_len for view in self._csr.values())
        threshold = int(seal_threshold) if seal_threshold is not None else DEFAULT_SEAL_THRESHOLD
        if total_tail > 0 and total_tail >= threshold:
            self.seal_deltas()
            return True
        return False

    def compact(self) -> int:
        """Atomically compact Tier 1 + Tier 2A + Tier 2B across all 6 relations.

        Builds and validates all 6 temporary CSR replacements before swapping live references
        or clearing delta buffers, preserving the prior valid state on any failure.
        """
        if not self.compact_monotonic:
            return 0
        if self._in_transaction:
            raise RuntimeError(
                "Cannot compact AsOfEdgeHistory while a staged timestamp transaction is active."
            )

        total_deltas = sum(view.delta_count for view in self._csr.values())
        if total_deltas == 0:
            return 0

        expected_counts = {
            rel: int(len(view.base_nbr)) + int(view.delta_count)
            for rel, view in self._csr.items()
        }
        staged: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for rel in ALL_RELATIONS:
            staged[rel] = self._build_compacted_csr_for_relation(self._csr[rel])

        self._validate_staged_csr_bundle(staged, expected_counts)

        # Atomic publication: assign all 6 validated Tier 1 CSRs and clear Tier 2A & 2B buffers.
        for rel in ALL_RELATIONS:
            new_indptr, new_nbr, new_slot = staged[rel]
            view = self._csr[rel]
            view.base_indptr = new_indptr
            view.base_nbr = new_nbr
            view.base_slot = new_slot
            view.sealed_indptr = _EMPTY_INDPTR
            view.sealed_nbr = _EMPTY_NBR
            view.sealed_slot = _EMPTY_SLOT
            view.sealed_count = 0
            view.clear_tail()

        self._compaction_count += 1
        return total_deltas

    def maybe_compact(self, min_delta_threshold: int | None = None) -> bool:
        """Run atomic compaction only if Tier 2 deltas reach threshold."""
        if not self.compact_monotonic or self._in_transaction:
            return False
        total_base = sum(len(view.base_nbr) for view in self._csr.values())
        total_delta = sum(view.delta_count for view in self._csr.values())
        threshold = (
            int(min_delta_threshold)
            if min_delta_threshold is not None
            else max(16_384, total_base // 8)
        )
        if total_delta > 0 and total_delta >= threshold:
            self.compact()
            return True
        return False

    def record_occurrence(
        self,
        relation: tuple[str, str, str],
        src_id: int,
        dst_id: int,
        t: float,
    ) -> None:
        """Record an edge occurrence at timestamp t.

        Must be called strictly POST-scoring in accordance with the atomic
        timestamp-batch policy.
        """
        if self.compact_monotonic:
            self.record_occurrence_compact(relation, src_id, dst_id, t)
            return

        if relation not in self._history:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
            )

        pair = (src_id, dst_id)
        pair_dict = self._history[relation]
        if pair not in pair_dict:
            pair_dict[pair] = [t]
        else:
            timestamps = pair_dict[pair]
            if timestamps and t < timestamps[-1]:
                raise ValueError(
                    f"Chronological monotonicity violated: attempted to record event at "
                    f"t={t} after latest recorded t={timestamps[-1]} on edge {pair} "
                    f"in relation {relation[1]}."
                )
            timestamps.append(t)

        if t > self._max_recorded_time:
            self._max_recorded_time = t

    def get_as_of(
        self,
        relation: tuple[str, str, str],
        src_id: int,
        dst_id: int,
        t: float,
    ) -> tuple[int, float, float, float]:
        """Query edge attributes strictly as-of timestamp t (t' < t).

        Returns:
            tuple of (recurrence_count, first_seen_time, last_seen_time, log_interval)
            If unobserved historically before t, returns (0, -1.0, -1.0, 0.0).
        """
        if self.compact_monotonic:
            if self._max_recorded_time >= 0.0 and t <= self._max_recorded_time:
                raise ValueError(
                    f"Compact monotonic edge history cannot answer retroactive query "
                    f"t={t} <= max_recorded_time={self._max_recorded_time}."
                )
            store = self._stores.get(relation)
            if store is None:
                raise KeyError(
                    f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
                )
            slot = store.pair_to_slot.get(_pack_pair(src_id, dst_id))
            if slot is None:
                return COLD_START_ATTRIBUTES
            cnt = int(store.count[slot])
            if cnt <= 0:
                return COLD_START_ATTRIBUTES
            first_seen = float(store.first_seen[slot])
            last_seen = float(store.last_seen[slot])
            interval = max(0.0, t - last_seen)
            return (cnt, first_seen, last_seen, math.log1p(interval))

        pair_dict = self._history.get(relation)
        if pair_dict is None:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {FORWARD_RELATIONS}"
            )

        timestamps = pair_dict.get((src_id, dst_id))
        if not timestamps:
            return COLD_START_ATTRIBUTES

        # bisect_left finds insertion index for t: all elements with index < idx have t_i < t
        idx = bisect.bisect_left(timestamps, t)
        if idx == 0:
            return COLD_START_ATTRIBUTES

        count = idx
        first_seen = timestamps[0]
        last_seen = timestamps[idx - 1]
        interval = max(0.0, t - last_seen)
        log_interval = math.log1p(interval)

        return (count, first_seen, last_seen, log_interval)

    def is_historically_visible(
        self,
        relation: tuple[str, str, str],
        src_id: int,
        dst_id: int,
        t: float,
    ) -> bool:
        """Return True if the edge occurred at least once strictly prior to timestamp t."""
        return self.get_as_of(relation, src_id, dst_id, t)[0] > 0

    def get_active_edges_as_of(
        self,
        relation: tuple[str, str, str],
        t: float,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, float, float, float]]]:
        """Return all directed pairs with at least one occurrence strictly prior to t.

        Returns:
            tuple of (edge_pairs, edge_attributes_as_of_t), sorted lexicographically.
        """
        if self.compact_monotonic:
            if self._max_recorded_time >= 0.0 and t <= self._max_recorded_time:
                raise ValueError(
                    f"Compact monotonic edge history cannot answer retroactive query "
                    f"t={t} <= max_recorded_time={self._max_recorded_time}."
                )
            store = self._stores.get(relation)
            if store is None:
                raise KeyError(f"Unknown relation '{relation}'")
            edges: list[tuple[int, int]] = []
            attrs: list[tuple[int, float, float, float]] = []
            srcs = store.src_id[: store.size].tolist()
            dsts = store.dst_id[: store.size].tolist()
            cnts = store.count[: store.size].tolist()
            firsts = store.first_seen[: store.size].tolist()
            lasts = store.last_seen[: store.size].tolist()
            items = [
                (
                    (srcs[i], dsts[i]),
                    (cnts[i], firsts[i], lasts[i], math.log1p(max(0.0, t - lasts[i]))),
                )
                for i in range(store.size)
                if cnts[i] > 0
            ]
            items.sort(key=lambda item: item[0])
            for pair, attr in items:
                edges.append(pair)
                attrs.append(attr)
            return edges, attrs

        pair_dict = self._history.get(relation)
        if pair_dict is None:
            raise KeyError(f"Unknown relation '{relation}'")

        edges = []
        attrs = []

        # Sort pairs for deterministic tensor construction
        for pair in sorted(pair_dict.keys()):
            attr = self.get_as_of(relation, pair[0], pair[1], t)
            if attr[0] > 0:
                edges.append(pair)
                attrs.append(attr)

        return edges, attrs

    def count_unique_pairs(self, relation: tuple[str, str, str]) -> int:
        """Total unique entity pairs observed in relation across entire history."""
        if self.compact_monotonic:
            store = self._stores.get(relation)
            return len(store.pair_to_slot) if store is not None else 0
        return len(self._history.get(relation, {}))

    @property
    def max_recorded_time(self) -> float:
        """Latest timestamp recorded in the history."""
        return self._max_recorded_time

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize edge history state cleanly without mutating live CSR or delta state."""
        if self._in_transaction:
            raise RuntimeError(
                "Cannot serialize AsOfEdgeHistory while a staged transaction is active."
            )
        if not self.compact_monotonic:
            return {
                "compact_monotonic": False,
                "max_recorded_time": self._max_recorded_time,
                "history": {str(r): dict(v) for r, v in self._history.items()},
            }
        return {
            "compact_monotonic": True,
            "max_recorded_time": self._max_recorded_time,
            "stores": {
                rel_key: self._stores[rel].to_state_dict()
                for rel_key, rel in (("R1", REL_R1), ("R2", REL_R2), ("R3", REL_R3))
            },
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> AsOfEdgeHistory:
        """Restore edge history state and materialize compacted Tier 1 CSR slabs."""
        is_compact = bool(data.get("compact_monotonic", True))
        hist = cls(compact_monotonic=is_compact)
        hist._max_recorded_time = float(data.get("max_recorded_time", -1.0))
        if not is_compact:
            rel_map = {str(r): r for r in FORWARD_RELATIONS}
            for r_str, pairs in data.get("history", {}).items():
                rel = rel_map[r_str]
                hist._history[rel] = {k: list(v) for k, v in pairs.items()}
            return hist

        stores_data = data["stores"]
        staged: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        expected_counts: dict[tuple[str, str, str], int] = {}
        for rel_key, rel, rev_rel in (
            ("R1", REL_R1, REL_R1_REV),
            ("R2", REL_R2, REL_R2_REV),
            ("R3", REL_R3, REL_R3_REV),
        ):
            store = _CompactRelationStore.from_state_dict(stores_data[rel_key])
            hist._stores[rel] = store
            valid_count = int(np.count_nonzero(store.count[: store.size] > 0)) if store.size else 0
            staged[rel] = cls._build_csr_from_store(store, reverse=False)
            staged[rev_rel] = cls._build_csr_from_store(store, reverse=True)
            expected_counts[rel] = valid_count
            expected_counts[rev_rel] = valid_count

        cls._validate_staged_csr_bundle(staged, expected_counts)
        for rel in ALL_RELATIONS:
            indptr, nbr, slot = staged[rel]
            view = hist._csr[rel]
            view.base_indptr = indptr
            view.base_nbr = nbr
            view.base_slot = slot
            view.sealed_indptr = _EMPTY_INDPTR
            view.sealed_nbr = _EMPTY_NBR
            view.sealed_slot = _EMPTY_SLOT
            view.sealed_count = 0
            view.clear_tail()
        return hist
