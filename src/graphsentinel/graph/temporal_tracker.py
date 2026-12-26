"""Temporal graph tracker coordinating causal graph state and atomic timestamp batching.

Implements the Revision 3 Atomic Timestamp-Batch Causality Invariant:
1. Construct / query graph state G_<t using only events strictly earlier than t.
2. Score every event at timestamp t using the same pre-update graph state G_<t.
3. Events sharing timestamp t do not influence one another during scoring.
4. After all events at timestamp t have been scored, commit the entire timestamp batch.
5. Advance to the next timestamp.
"""

from __future__ import annotations

import bisect
import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from graphsentinel.graph.edge_history import AsOfEdgeHistory
from graphsentinel.graph.entity_index import EntityIndexer
from graphsentinel.graph.schema import (
    REL_R1,
    REL_R2,
    REL_R3,
)

_TRIPLE_NODE_LIMIT: Final[int] = 1 << 20
_INITIAL_NODE_CAPACITY: Final[int] = 4096


def _pack_triple(u: int, s: int, d: int) -> int | tuple[int, int, int]:
    """Pack three 20-bit entity IDs into one 60-bit int, with tuple fallback."""
    if 0 <= u < _TRIPLE_NODE_LIMIT and 0 <= s < _TRIPLE_NODE_LIMIT and 0 <= d < _TRIPLE_NODE_LIMIT:
        return (u << 40) | (s << 20) | d
    return (u, s, d)


def validate_finite_timestamp(t: Any) -> float:
    """Validate that timestamp is a strictly numeric, non-Boolean, finite real number.

    Args:
        t: Timestamp value to validate.

    Returns:
        float representation of t.

    Raises:
        TypeError: If t is a bool or not an int/float.
        ValueError: If t is NaN, +inf, or -inf.
    """
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise TypeError(
            f"Timestamp must be a numeric int or float (non-Boolean); got {type(t).__name__}"
        )
    if math.isnan(t) or math.isinf(t):
        raise ValueError(f"Timestamp must be a finite real number; got {t}")
    return float(t)


@dataclass(frozen=True)
class EventGraphContext:
    """Immutable scoring context for a candidate authentication event e = (t, u, s, d).

    All edge attributes and historical flags reflect strictly historical state as-of t^- (t' < t).
    """

    timestamp: float
    user_id: int
    src_host_id: int
    dst_host_id: int
    user_name: str
    src_host_name: str
    dst_host_name: str

    # As-of edge attributes: (recurrence_count, first_seen_time, last_seen_time, log_interval)
    r1_attrs: tuple[int, float, float, float]
    r2_attrs: tuple[int, float, float, float]
    r3_attrs: tuple[int, float, float, float]

    # Historical visibility flags strictly prior to timestamp t
    r1_is_historical: bool
    r2_is_historical: bool
    r3_is_historical: bool

    # Novelty flags relative to frozen training vocabulary (T1 = 691,200s)
    user_novel_vs_training: bool
    src_host_novel_vs_training: bool
    dst_host_novel_vs_training: bool


@dataclass
class TransactionJournal:
    """Delta transaction journal tracking pre-mutation state for affected keys in a batch."""

    # (rel, (src, dst)) -> (was_present: bool, original_length: int)
    edge_history_journal: dict[
        tuple[tuple[str, str, str], tuple[int, int]], tuple[bool, int]
    ] = field(default_factory=dict)

    # Compact edge mutations recorded in chronological order for LIFO rollback:
    # (rel, src_id, dst_id, slot, is_new, prev_count, prev_first, prev_last)
    compact_edge_ops: list[
        tuple[tuple[str, str, str], int, int, int, bool, int, float, float]
    ] = field(default_factory=list)

    # (u, s, d) -> (was_present: bool, previous_timestamp: float | None)
    triple_history_journal: dict[Any, tuple[bool, float | None]] = field(
        default_factory=dict
    )

    # Legacy structural journals
    user_out_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    user_src_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    user_events_journal: dict[int, tuple[bool, int]] = field(default_factory=dict)

    host_in_users_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    host_out_users_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    host_in_hosts_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    host_out_hosts_journal: dict[int, tuple[bool, set[int]]] = field(default_factory=dict)
    host_events_journal: dict[int, tuple[bool, int]] = field(default_factory=dict)

    # Compact structural & active universe delta journals
    compact_user_prev: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    compact_host_prev: dict[int, tuple[int, int, int, int, int, int]] = field(
        default_factory=dict
    )
    added_active_users: list[int] = field(default_factory=list)
    added_active_dst_hosts: list[int] = field(default_factory=list)
    added_active_src_hosts: list[int] = field(default_factory=list)
    prev_r3_in_deg: dict[int, int | None] = field(default_factory=dict)

    # Scalar state checkpoints
    checkpoint_last_committed_time: float = -1.0
    checkpoint_committed_generation: int = 0
    checkpoint_committed_user_count: int = 0
    checkpoint_committed_host_count: int = 0


class TemporalGraphTracker:
    """Manages the chronological evolution of the heterogeneous USER/HOST interaction graph."""

    def __init__(
        self,
        compact_mode: bool = False,
        compaction_threshold: int | None = None,
        seal_threshold: int | None = None,
    ) -> None:
        self.compact_mode = bool(compact_mode)
        self._compaction_threshold = compaction_threshold
        self._seal_threshold = seal_threshold
        self.indexer = EntityIndexer()
        self.edge_history = AsOfEdgeHistory(compact_monotonic=self.compact_mode)

        # Unique instance ID and generation tracking
        self._tracker_instance_id: str = f"tracker_{uuid.uuid4().hex[:12]}"
        self._committed_generation: int = 0
        self._committed_user_count: int = 0
        self._committed_host_count: int = 0

        # Exact historical canonical authentication triples
        self._triple_history: dict[Any, float] = {}

        if self.compact_mode:
            # Dense structure-of-arrays node counters (zero dict[int, set[int]] overhead)
            self._user_cap: int = _INITIAL_NODE_CAPACITY
            self._u_r1_out_deg = np.zeros(self._user_cap, dtype=np.int32)
            self._u_events = np.zeros(self._user_cap, dtype=np.int32)
            self._u_distinct_hosts = np.zeros(self._user_cap, dtype=np.int32)
            self._u_active_flag = np.zeros(self._user_cap, dtype=np.uint8)

            self._host_cap: int = _INITIAL_NODE_CAPACITY
            self._h_r3_in_deg = np.zeros(self._host_cap, dtype=np.int32)
            self._h_r3_out_deg = np.zeros(self._host_cap, dtype=np.int32)
            self._h_events = np.zeros(self._host_cap, dtype=np.int32)
            self._h_distinct_users = np.zeros(self._host_cap, dtype=np.int32)
            self._h_active_dst_flag = np.zeros(self._host_cap, dtype=np.uint8)
            self._h_active_src_flag = np.zeros(self._host_cap, dtype=np.uint8)

            # Cached O(1) sorted active entity universes & R3 in-degree map for NegativeSampler
            self._active_users_sorted: list[int] = []
            self._active_users_set: set[int] = set()
            self._active_dst_hosts_sorted: list[int] = []
            self._active_dst_hosts_set: set[int] = set()
            self._active_src_hosts_sorted: list[int] = []
            self._active_src_hosts_set: set[int] = set()
            self._r3_in_degrees_map: dict[int, int] = {}

            self._user_out_degree: dict[int, set[int]] = {}
            self._user_src_degree: dict[int, set[int]] = {}
            self._user_events: dict[int, int] = {}
            self._host_in_users: dict[int, set[int]] = {}
            self._host_out_users: dict[int, set[int]] = {}
            self._host_in_hosts: dict[int, set[int]] = {}
            self._host_out_hosts: dict[int, set[int]] = {}
            self._host_events: dict[int, int] = {}
        else:
            # Legacy dynamic node-level structural tracking
            self._user_out_degree = {}  # user -> set of dst_hosts (R1)
            self._user_src_degree = {}  # user -> set of src_hosts (R2)
            self._user_events = {}  # user -> canonical authentication event count

            self._host_in_users = {}  # host -> set of users logging in (R1 dst)
            self._host_out_users = {}  # host -> set of users originating (R2 src)
            self._host_in_hosts = {}  # host -> set of client hosts (R3 dst)
            self._host_out_hosts = {}  # host -> set of server hosts (R3 src)
            self._host_events = {}  # host -> canonical authentication event count

        # Atomic Timestamp-Batch Tracking
        self._current_batch_time: float | None = None
        self._staged_batch: list[tuple[int, int, int, float]] = []
        self._last_committed_time: float = -1.0

    def _ensure_user_cap(self, uid: int) -> None:
        if uid >= self._user_cap:
            new_cap = max(self._user_cap * 2, uid + 1024)
            for name in ("_u_r1_out_deg", "_u_events", "_u_distinct_hosts", "_u_active_flag"):
                old = getattr(self, name)
                arr = np.zeros(new_cap, dtype=old.dtype)
                arr[: self._user_cap] = old
                setattr(self, name, arr)
            self._user_cap = new_cap

    def _ensure_host_cap(self, hid: int) -> None:
        if hid >= self._host_cap:
            new_cap = max(self._host_cap * 2, hid + 1024)
            for name in (
                "_h_r3_in_deg",
                "_h_r3_out_deg",
                "_h_events",
                "_h_distinct_users",
                "_h_active_dst_flag",
                "_h_active_src_flag",
            ):
                old = getattr(self, name)
                arr = np.zeros(new_cap, dtype=old.dtype)
                arr[: self._host_cap] = old
                setattr(self, name, arr)
            self._host_cap = new_cap

    @property
    def tracker_instance_id(self) -> str:
        """Unique instance identifier for this tracker session."""
        return self._tracker_instance_id

    @property
    def committed_generation(self) -> int:
        """Monotonically increasing committed batch generation counter."""
        return self._committed_generation

    @property
    def committed_user_count(self) -> int:
        """Number of interned users committed strictly prior to current batch."""
        return self._committed_user_count

    @property
    def committed_host_count(self) -> int:
        """Number of interned hosts committed strictly prior to current batch."""
        return self._committed_host_count

    def is_historical_triple(self, u: int, s: int, d: int, t: float) -> bool:
        """Return True if exact triple (u, s, d) occurred strictly prior to timestamp t."""
        t_val = validate_finite_timestamp(t)
        key = _pack_triple(u, s, d) if self.compact_mode else (u, s, d)
        last_t = self._triple_history.get(key)
        return last_t is not None and last_t < t_val

    def clear_staged_batch(self) -> None:
        """Discard any currently uncommitted staged events without mutating committed history."""
        self._current_batch_time = None
        self._staged_batch.clear()

    def get_cached_active_universes(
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
        """Return pre-cached active entity universes strictly prior to query_time in O(1)."""
        if not self.compact_mode:
            raise RuntimeError(
                "Cached active universes require TemporalGraphTracker(compact_mode=True)"
            )
        valid_t = validate_finite_timestamp(query_time)
        if self._last_committed_time >= 0.0 and valid_t <= self._last_committed_time:
            raise ValueError(
                f"Causality violation: cached active universe requested at t={valid_t} <= "
                f"last_committed_time={self._last_committed_time}."
            )
        return (
            self._active_users_sorted,
            self._active_users_set,
            self._active_dst_hosts_sorted,
            self._active_dst_hosts_set,
            self._active_src_hosts_sorted,
            self._active_src_hosts_set,
            self._r3_in_degrees_map,
        )

    def query_event_context(
        self,
        t: float,
        user: str,
        src_host: str,
        dst_host: str,
    ) -> EventGraphContext:
        """Query the pre-update graph context for event e = (t, user, src_host, dst_host).

        Guaranteed leak-free: queries as-of t strictly prior to event's commit.
        """
        t_val = validate_finite_timestamp(t)

        # Intern entities to obtain integer IDs (does NOT add edges or update graph topology)
        user_id = self.indexer.intern_user(user)
        src_id = self.indexer.intern_host(src_host)
        dst_id = self.indexer.intern_host(dst_host)

        # Query As-Of Edge Attributes strictly prior to timestamp t (t' < t)
        r1_attrs = self.edge_history.get_as_of(REL_R1, user_id, dst_id, t_val)
        r2_attrs = self.edge_history.get_as_of(REL_R2, user_id, src_id, t_val)
        r3_attrs = self.edge_history.get_as_of(REL_R3, src_id, dst_id, t_val)

        r1_hist = r1_attrs[0] > 0
        r2_hist = r2_attrs[0] > 0
        r3_hist = r3_attrs[0] > 0

        # Training vocabulary novelty flags
        u_novel = self.indexer.is_novel_user(user)
        s_novel = self.indexer.is_novel_host(src_host)
        d_novel = self.indexer.is_novel_host(dst_host)

        return EventGraphContext(
            timestamp=t_val,
            user_id=user_id,
            src_host_id=src_id,
            dst_host_id=dst_id,
            user_name=user,
            src_host_name=src_host,
            dst_host_name=dst_host,
            r1_attrs=r1_attrs,
            r2_attrs=r2_attrs,
            r3_attrs=r3_attrs,
            r1_is_historical=r1_hist,
            r2_is_historical=r2_hist,
            r3_is_historical=r3_hist,
            user_novel_vs_training=u_novel,
            src_host_novel_vs_training=s_novel,
            dst_host_novel_vs_training=d_novel,
        )

    def stage_event(
        self,
        t: float,
        user: str,
        src_host: str,
        dst_host: str,
    ) -> None:
        """Stage an event for inclusion in the atomic timestamp batch at second t."""
        t_val = validate_finite_timestamp(t)

        if t_val <= self._last_committed_time:
            raise ValueError(
                f"Chronological regression: cannot stage event at t={t_val} <= "
                f"committed t={self._last_committed_time}"
            )

        if self._current_batch_time is not None and t_val != self._current_batch_time:
            raise RuntimeError(
                f"Batch timestamp conflict: current batch is at t={self._current_batch_time}, "
                f"cannot stage event at t={t_val} without committing previous batch first."
            )

        self._current_batch_time = t_val
        user_id = self.indexer.intern_user(user)
        src_id = self.indexer.intern_host(src_host)
        dst_id = self.indexer.intern_host(dst_host)
        self._staged_batch.append((user_id, src_id, dst_id, t_val))

    def _snapshot_compact_user(self, uid: int, journal: TransactionJournal) -> None:
        self._ensure_user_cap(uid)
        if uid not in journal.compact_user_prev:
            journal.compact_user_prev[uid] = (
                int(self._u_r1_out_deg[uid]),
                int(self._u_events[uid]),
                int(self._u_distinct_hosts[uid]),
                int(self._u_active_flag[uid]),
            )

    def _snapshot_compact_host(self, hid: int, journal: TransactionJournal) -> None:
        self._ensure_host_cap(hid)
        if hid not in journal.compact_host_prev:
            journal.compact_host_prev[hid] = (
                int(self._h_r3_in_deg[hid]),
                int(self._h_r3_out_deg[hid]),
                int(self._h_events[hid]),
                int(self._h_distinct_users[hid]),
                int(self._h_active_dst_flag[hid]),
                int(self._h_active_src_flag[hid]),
            )

    def commit_timestamp_batch(self, t: float | None = None) -> int:
        """Commit all staged events at the current batch timestamp.

        Enforces transactional atomicity with exact delta-based rollback on failure.
        Updates edge history (R1, R2, R3), triple history, and node structural statistics.
        Returns the number of events committed in the batch.
        """
        t_val: float | None = validate_finite_timestamp(t) if t is not None else None

        if self._current_batch_time is None:
            if t_val is None:
                return 0  # Documented empty no-op
            if t_val <= self._last_committed_time:
                raise ValueError(
                    f"Chronological regression or duplicate commit: requested commit at t={t_val}, "
                    f"but last committed timestamp was t={self._last_committed_time}."
                )
            raise ValueError(
                f"Cannot commit non-existent batch at t={t_val}: "
                f"no events have been staged for this timestamp."
            )

        batch_time = self._current_batch_time
        if t_val is not None and t_val != batch_time:
            raise ValueError(
                f"Commit timestamp mismatch: staged batch is at t={batch_time}, "
                f"but commit was requested for t={t_val}."
            )

        if batch_time <= self._last_committed_time:
            raise ValueError(
                f"Chronological regression: staged batch at t={batch_time} "
                f"is not strictly greater than last committed timestamp "
                f"t={self._last_committed_time}."
            )

        journal = TransactionJournal(
            checkpoint_last_committed_time=self._last_committed_time,
            checkpoint_committed_generation=self._committed_generation,
            checkpoint_committed_user_count=self._committed_user_count,
            checkpoint_committed_host_count=self._committed_host_count,
        )

        if self.compact_mode:
            self.edge_history.begin_transaction()
        committed_count = 0
        try:
            committed_count = len(self._staged_batch)

            if self.compact_mode:
                edge_history = self.edge_history
                for u, s, d, event_t in self._staged_batch:
                    self._snapshot_compact_user(u, journal)
                    self._snapshot_compact_host(s, journal)
                    if s != d:
                        self._snapshot_compact_host(d, journal)

                    # R1: u -> d
                    in_r2_ud = edge_history.has_pair(REL_R2, u, d)
                    is_new_r1, slot1, pc1, pf1, pl1 = edge_history.record_occurrence_compact(
                        REL_R1, u, d, event_t
                    )
                    journal.compact_edge_ops.append((REL_R1, u, d, slot1, is_new_r1, pc1, pf1, pl1))
                    if is_new_r1:
                        self._u_r1_out_deg[u] += 1
                        if not in_r2_ud:
                            self._u_distinct_hosts[u] += 1
                            self._h_distinct_users[d] += 1

                    # R2: u -> s
                    in_r1_us = edge_history.has_pair(REL_R1, u, s)
                    is_new_r2, slot2, pc2, pf2, pl2 = edge_history.record_occurrence_compact(
                        REL_R2, u, s, event_t
                    )
                    journal.compact_edge_ops.append((REL_R2, u, s, slot2, is_new_r2, pc2, pf2, pl2))
                    if is_new_r2 and not in_r1_us:
                        self._u_distinct_hosts[u] += 1
                        self._h_distinct_users[s] += 1

                    # R3: s -> d
                    is_new_r3, slot3, pc3, pf3, pl3 = edge_history.record_occurrence_compact(
                        REL_R3, s, d, event_t
                    )
                    journal.compact_edge_ops.append((REL_R3, s, d, slot3, is_new_r3, pc3, pf3, pl3))
                    if is_new_r3:
                        self._h_r3_out_deg[s] += 1
                        self._h_r3_in_deg[d] += 1
                        if d not in journal.prev_r3_in_deg:
                            journal.prev_r3_in_deg[d] = self._r3_in_degrees_map.get(d)
                        self._r3_in_degrees_map[d] = int(self._h_r3_in_deg[d])

                    # Event counts
                    self._u_events[u] += 1
                    self._h_events[d] += 1
                    if s != d:
                        self._h_events[s] += 1

                    # Active entity universes
                    if self._u_active_flag[u] == 0:
                        self._u_active_flag[u] = 1
                        bisect.insort(self._active_users_sorted, u)
                        self._active_users_set.add(u)
                        journal.added_active_users.append(u)

                    if self._h_active_dst_flag[d] == 0:
                        self._h_active_dst_flag[d] = 1
                        bisect.insort(self._active_dst_hosts_sorted, d)
                        self._active_dst_hosts_set.add(d)
                        journal.added_active_dst_hosts.append(d)
                        if d not in journal.prev_r3_in_deg:
                            journal.prev_r3_in_deg[d] = self._r3_in_degrees_map.get(d)
                        self._r3_in_degrees_map.setdefault(d, 0)

                    if self._h_active_src_flag[s] == 0:
                        self._h_active_src_flag[s] = 1
                        bisect.insort(self._active_src_hosts_sorted, s)
                        self._active_src_hosts_set.add(s)
                        journal.added_active_src_hosts.append(s)

                    # Triple history
                    tkey = _pack_triple(u, s, d)
                    if tkey not in journal.triple_history_journal:
                        was_present = tkey in self._triple_history
                        prev_val = self._triple_history.get(tkey)
                        journal.triple_history_journal[tkey] = (was_present, prev_val)
                    self._triple_history[tkey] = event_t
            else:
                for u, s, d, event_t in self._staged_batch:
                    # 1. Edge history mutation & journaling
                    for rel, src_node, dst_node in (
                        (REL_R1, u, d),
                        (REL_R2, u, s),
                        (REL_R3, s, d),
                    ):
                        pair = (src_node, dst_node)
                        pdict = self.edge_history._history[rel]
                        if (rel, pair) not in journal.edge_history_journal:
                            was_present = pair in pdict
                            orig_len = len(pdict[pair]) if was_present else 0
                            journal.edge_history_journal[(rel, pair)] = (was_present, orig_len)
                        self.edge_history.record_occurrence(rel, src_node, dst_node, event_t)

                    # 2. Triple history mutation & journaling
                    triple = (u, s, d)
                    if triple not in journal.triple_history_journal:
                        was_present = triple in self._triple_history
                        prev_val = self._triple_history.get(triple)
                        journal.triple_history_journal[triple] = (was_present, prev_val)
                    self._triple_history[triple] = event_t

                    # 3. User structural stats
                    if u not in journal.user_out_journal:
                        was_present = u in self._user_out_degree
                        journal.user_out_journal[u] = (was_present, set())
                    u_out_set = self._user_out_degree.setdefault(u, set())
                    if d not in u_out_set:
                        journal.user_out_journal[u][1].add(d)
                        u_out_set.add(d)

                    if u not in journal.user_src_journal:
                        was_present = u in self._user_src_degree
                        journal.user_src_journal[u] = (was_present, set())
                    u_src_set = self._user_src_degree.setdefault(u, set())
                    if s not in u_src_set:
                        journal.user_src_journal[u][1].add(s)
                        u_src_set.add(s)

                    if u not in journal.user_events_journal:
                        was_present = u in self._user_events
                        prev_count = self._user_events.get(u, 0)
                        journal.user_events_journal[u] = (was_present, prev_count)
                    self._user_events[u] = self._user_events.get(u, 0) + 1

                    # 4. Host structural stats
                    if d not in journal.host_in_users_journal:
                        was_present = d in self._host_in_users
                        journal.host_in_users_journal[d] = (was_present, set())
                    h_in_u_set = self._host_in_users.setdefault(d, set())
                    if u not in h_in_u_set:
                        journal.host_in_users_journal[d][1].add(u)
                        h_in_u_set.add(u)

                    if s not in journal.host_out_users_journal:
                        was_present = s in self._host_out_users
                        journal.host_out_users_journal[s] = (was_present, set())
                    h_out_u_set = self._host_out_users.setdefault(s, set())
                    if u not in h_out_u_set:
                        journal.host_out_users_journal[s][1].add(u)
                        h_out_u_set.add(u)

                    if d not in journal.host_in_hosts_journal:
                        was_present = d in self._host_in_hosts
                        journal.host_in_hosts_journal[d] = (was_present, set())
                    h_in_h_set = self._host_in_hosts.setdefault(d, set())
                    if s not in h_in_h_set:
                        journal.host_in_hosts_journal[d][1].add(s)
                        h_in_h_set.add(s)

                    if s not in journal.host_out_hosts_journal:
                        was_present = s in self._host_out_hosts
                        journal.host_out_hosts_journal[s] = (was_present, set())
                    h_out_h_set = self._host_out_hosts.setdefault(s, set())
                    if d not in h_out_h_set:
                        journal.host_out_hosts_journal[s][1].add(d)
                        h_out_h_set.add(d)

                    if d not in journal.host_events_journal:
                        was_present = d in self._host_events
                        prev_count = self._host_events.get(d, 0)
                        journal.host_events_journal[d] = (was_present, prev_count)
                    self._host_events[d] = self._host_events.get(d, 0) + 1
                    if s != d:
                        if s not in journal.host_events_journal:
                            was_present = s in self._host_events
                            prev_count = self._host_events.get(s, 0)
                            journal.host_events_journal[s] = (was_present, prev_count)
                        self._host_events[s] = self._host_events.get(s, 0) + 1

            self._last_committed_time = batch_time
            self._committed_user_count = self.indexer.num_users
            self._committed_host_count = self.indexer.num_hosts
            self._committed_generation += 1

            self._current_batch_time = None
            self._staged_batch.clear()
            if self.compact_mode:
                self.edge_history.commit_transaction()

        except (Exception, KeyboardInterrupt):
            if self.compact_mode:
                # LIFO rollback of edge store & adjacency
                for rel, src_id, dst_id, slot, is_new, pc, pf, pl in reversed(
                    journal.compact_edge_ops
                ):
                    self.edge_history.rollback_compact_occurrence(
                        rel, src_id, dst_id, slot, is_new, pc, pf, pl
                    )
                self.edge_history._max_recorded_time = journal.checkpoint_last_committed_time

                # Rollback triple history
                for tkey, (was_present, prev_val) in journal.triple_history_journal.items():
                    if not was_present:
                        self._triple_history.pop(tkey, None)
                    else:
                        self._triple_history[tkey] = prev_val

                # Rollback active universes
                for u in journal.added_active_users:
                    self._active_users_set.discard(u)
                    idx_u = bisect.bisect_left(self._active_users_sorted, u)
                    if (
                        idx_u < len(self._active_users_sorted)
                        and self._active_users_sorted[idx_u] == u
                    ):
                        del self._active_users_sorted[idx_u]
                for d in journal.added_active_dst_hosts:
                    self._active_dst_hosts_set.discard(d)
                    idx_d = bisect.bisect_left(self._active_dst_hosts_sorted, d)
                    if (
                        idx_d < len(self._active_dst_hosts_sorted)
                        and self._active_dst_hosts_sorted[idx_d] == d
                    ):
                        del self._active_dst_hosts_sorted[idx_d]
                for s in journal.added_active_src_hosts:
                    self._active_src_hosts_set.discard(s)
                    idx_s = bisect.bisect_left(self._active_src_hosts_sorted, s)
                    if (
                        idx_s < len(self._active_src_hosts_sorted)
                        and self._active_src_hosts_sorted[idx_s] == s
                    ):
                        del self._active_src_hosts_sorted[idx_s]
                for d, prev_deg in journal.prev_r3_in_deg.items():
                    if prev_deg is None:
                        self._r3_in_degrees_map.pop(d, None)
                    else:
                        self._r3_in_degrees_map[d] = prev_deg

                # Rollback compact structural arrays
                for uid, (r1_o, ev_c, d_h, act) in journal.compact_user_prev.items():
                    self._u_r1_out_deg[uid] = r1_o
                    self._u_events[uid] = ev_c
                    self._u_distinct_hosts[uid] = d_h
                    self._u_active_flag[uid] = act
                for hid, vals in journal.compact_host_prev.items():
                    in_d, out_d, ev_c, d_u, act_d, act_s = vals
                    self._h_r3_in_deg[hid] = in_d
                    self._h_r3_out_deg[hid] = out_d
                    self._h_events[hid] = ev_c
                    self._h_distinct_users[hid] = d_u
                    self._h_active_dst_flag[hid] = act_d
                    self._h_active_src_flag[hid] = act_s
            else:
                # Rollback legacy edge history
                for (rel, pair), (was_present, orig_len) in journal.edge_history_journal.items():
                    pdict = self.edge_history._history[rel]
                    if not was_present:
                        pdict.pop(pair, None)
                    else:
                        del pdict[pair][orig_len:]

                # Rollback triple history
                for triple, (was_present, prev_val) in journal.triple_history_journal.items():
                    if not was_present:
                        self._triple_history.pop(triple, None)
                    else:
                        self._triple_history[triple] = prev_val

                # Rollback user structural stats
                for u, (was_present, added_dsts) in journal.user_out_journal.items():
                    if not was_present:
                        self._user_out_degree.pop(u, None)
                    else:
                        self._user_out_degree[u].difference_update(added_dsts)

                for u, (was_present, added_srcs) in journal.user_src_journal.items():
                    if not was_present:
                        self._user_src_degree.pop(u, None)
                    else:
                        self._user_src_degree[u].difference_update(added_srcs)

                for u, (was_present, prev_count) in journal.user_events_journal.items():
                    if not was_present:
                        self._user_events.pop(u, None)
                    else:
                        self._user_events[u] = prev_count

                # Rollback host structural stats
                for h, (was_present, added_users) in journal.host_in_users_journal.items():
                    if not was_present:
                        self._host_in_users.pop(h, None)
                    else:
                        self._host_in_users[h].difference_update(added_users)

                for h, (was_present, added_users) in journal.host_out_users_journal.items():
                    if not was_present:
                        self._host_out_users.pop(h, None)
                    else:
                        self._host_out_users[h].difference_update(added_users)

                for h, (was_present, added_hosts) in journal.host_in_hosts_journal.items():
                    if not was_present:
                        self._host_in_hosts.pop(h, None)
                    else:
                        self._host_in_hosts[h].difference_update(added_hosts)

                for h, (was_present, added_hosts) in journal.host_out_hosts_journal.items():
                    if not was_present:
                        self._host_out_hosts.pop(h, None)
                    else:
                        self._host_out_hosts[h].difference_update(added_hosts)

                for h, (was_present, prev_count) in journal.host_events_journal.items():
                    if not was_present:
                        self._host_events.pop(h, None)
                    else:
                        self._host_events[h] = prev_count

            # Rollback scalar state
            self._last_committed_time = journal.checkpoint_last_committed_time
            self._committed_generation = journal.checkpoint_committed_generation
            self._committed_user_count = journal.checkpoint_committed_user_count
            self._committed_host_count = journal.checkpoint_committed_host_count

            raise
        finally:
            if self.compact_mode:
                self.edge_history.end_transaction()

        if self.compact_mode:
            if not self.edge_history.maybe_compact(self._compaction_threshold):
                self.edge_history.maybe_seal(self._seal_threshold)

        return committed_count

    def get_user_structural_features(self, user_id: int) -> tuple[float, float, float, float]:
        """Return (in_deg, out_deg, total_events, distinct_hosts) as-of committed."""
        if self.compact_mode:
            if user_id < 0 or user_id >= self._user_cap:
                return (0.0, 0.0, 0.0, 0.0)
            return (
                0.0,
                float(self._u_r1_out_deg[user_id]),
                float(self._u_events[user_id]),
                float(self._u_distinct_hosts[user_id]),
            )
        in_deg = 0.0
        out_deg = float(len(self._user_out_degree.get(user_id, set())))
        total_ev = float(self._user_events.get(user_id, 0))
        distinct_hosts = float(
            len(
                self._user_out_degree.get(user_id, set())
                | self._user_src_degree.get(user_id, set())
            )
        )
        return (in_deg, out_deg, total_ev, distinct_hosts)

    def get_host_structural_features(self, host_id: int) -> tuple[float, float, float, float]:
        """Return (in_deg, out_deg, total_events, distinct_users) as-of committed."""
        if self.compact_mode:
            if host_id < 0 or host_id >= self._host_cap:
                return (0.0, 0.0, 0.0, 0.0)
            return (
                float(self._h_r3_in_deg[host_id]),
                float(self._h_r3_out_deg[host_id]),
                float(self._h_events[host_id]),
                float(self._h_distinct_users[host_id]),
            )
        in_deg = float(len(self._host_in_hosts.get(host_id, set())))
        out_deg = float(len(self._host_out_hosts.get(host_id, set())))
        total_ev = float(self._host_events.get(host_id, 0))
        distinct_users = float(
            len(
                self._host_in_users.get(host_id, set())
                | self._host_out_users.get(host_id, set())
            )
        )
        return (in_deg, out_deg, total_ev, distinct_users)

    def get_user_structural_features_batch(self, node_ids: np.ndarray) -> np.ndarray:
        """Vectorized gather of (N, 4) float32 user structural features for node_ids."""
        n = len(node_ids)
        out = np.zeros((n, 4), dtype=np.float32)
        if n == 0:
            return out
        if not self.compact_mode:
            for idx, gid in enumerate(node_ids.tolist()):
                out[idx] = self.get_user_structural_features(int(gid))
            return out

        valid = (node_ids >= 0) & (node_ids < self._user_cap)
        if bool(np.all(valid)):
            out[:, 1] = self._u_r1_out_deg[node_ids]
            out[:, 2] = self._u_events[node_ids]
            out[:, 3] = self._u_distinct_hosts[node_ids]
        elif bool(np.any(valid)):
            v_ids = node_ids[valid]
            out[valid, 1] = self._u_r1_out_deg[v_ids]
            out[valid, 2] = self._u_events[v_ids]
            out[valid, 3] = self._u_distinct_hosts[v_ids]
        return out

    def get_host_structural_features_batch(self, node_ids: np.ndarray) -> np.ndarray:
        """Vectorized gather of (N, 4) float32 host structural features for node_ids."""
        n = len(node_ids)
        out = np.zeros((n, 4), dtype=np.float32)
        if n == 0:
            return out
        if not self.compact_mode:
            for idx, gid in enumerate(node_ids.tolist()):
                out[idx] = self.get_host_structural_features(int(gid))
            return out

        valid = (node_ids >= 0) & (node_ids < self._host_cap)
        if bool(np.all(valid)):
            out[:, 0] = self._h_r3_in_deg[node_ids]
            out[:, 1] = self._h_r3_out_deg[node_ids]
            out[:, 2] = self._h_events[node_ids]
            out[:, 3] = self._h_distinct_users[node_ids]
        elif bool(np.any(valid)):
            v_ids = node_ids[valid]
            out[valid, 0] = self._h_r3_in_deg[v_ids]
            out[valid, 1] = self._h_r3_out_deg[v_ids]
            out[valid, 2] = self._h_events[v_ids]
            out[valid, 3] = self._h_distinct_users[v_ids]
        return out

    def get_host_distinct_hosts_contacted(self, host_id: int) -> float:
        """Return distinct peer hosts contacted: |{s | (s -> H) in R3} U {d | (H -> d) in R3}|."""
        if self.compact_mode:
            from graphsentinel.graph.schema import REL_R3_REV

            peers: set[int] = set(self.edge_history.iter_neighbor_ids(REL_R3, host_id))
            peers.update(self.edge_history.iter_neighbor_ids(REL_R3_REV, host_id))
            return float(len(peers))
        return float(
            len(
                self._host_in_hosts.get(host_id, set())
                | self._host_out_hosts.get(host_id, set())
            )
        )

    def compact_history(self) -> int:
        """Atomically compact Two-Tier CSR deltas when no staged transaction is active."""
        if not self.compact_mode:
            return 0
        if self._staged_batch:
            raise RuntimeError(
                "Cannot compact TemporalGraphTracker while a staged timestamp batch is active."
            )
        return self.edge_history.compact()

    @property
    def last_committed_time(self) -> float:
        """Timestamp of the most recently committed batch."""
        return self._last_committed_time

    @property
    def staged_event_count(self) -> int:
        """Number of events currently staged for the active timestamp."""
        return len(self._staged_batch)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize committed tracker state for D4 boundary reuse."""
        if not self.compact_mode:
            raise RuntimeError(
                "State serialization is supported for TemporalGraphTracker(compact_mode=True)"
            )
        if self._staged_batch:
            raise RuntimeError("Cannot serialize tracker with uncommitted staged events")
        nu = self._committed_user_count
        nh = self._committed_host_count
        return {
            "compact_mode": True,
            "tracker_instance_id": self._tracker_instance_id,
            "committed_generation": self._committed_generation,
            "committed_user_count": nu,
            "committed_host_count": nh,
            "last_committed_time": self._last_committed_time,
            "indexer": self.indexer.to_dict(),
            "edge_history": self.edge_history.to_state_dict(),
            "triple_history": dict(self._triple_history),
            "u_r1_out_deg": self._u_r1_out_deg[:nu].copy(),
            "u_events": self._u_events[:nu].copy(),
            "u_distinct_hosts": self._u_distinct_hosts[:nu].copy(),
            "u_active_flag": self._u_active_flag[:nu].copy(),
            "h_r3_in_deg": self._h_r3_in_deg[:nh].copy(),
            "h_r3_out_deg": self._h_r3_out_deg[:nh].copy(),
            "h_events": self._h_events[:nh].copy(),
            "h_distinct_users": self._h_distinct_users[:nh].copy(),
            "h_active_dst_flag": self._h_active_dst_flag[:nh].copy(),
            "h_active_src_flag": self._h_active_src_flag[:nh].copy(),
            "active_users_sorted": list(self._active_users_sorted),
            "active_dst_hosts_sorted": list(self._active_dst_hosts_sorted),
            "active_src_hosts_sorted": list(self._active_src_hosts_sorted),
            "r3_in_degrees_map": dict(self._r3_in_degrees_map),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> TemporalGraphTracker:
        """Restore committed TemporalGraphTracker from state dict."""
        tracker = cls(compact_mode=bool(data.get("compact_mode", True)))
        tracker._tracker_instance_id = str(data["tracker_instance_id"])
        tracker._committed_generation = int(data["committed_generation"])
        nu = int(data["committed_user_count"])
        nh = int(data["committed_host_count"])
        tracker._committed_user_count = nu
        tracker._committed_host_count = nh
        tracker._last_committed_time = float(data["last_committed_time"])
        tracker.indexer = EntityIndexer.from_dict(data["indexer"])
        tracker.edge_history = AsOfEdgeHistory.from_state_dict(data["edge_history"])
        tracker._triple_history = dict(data["triple_history"])

        tracker._ensure_user_cap(max(nu, 1))
        tracker._ensure_host_cap(max(nh, 1))
        if nu > 0:
            tracker._u_r1_out_deg[:nu] = data["u_r1_out_deg"]
            tracker._u_events[:nu] = data["u_events"]
            tracker._u_distinct_hosts[:nu] = data["u_distinct_hosts"]
            tracker._u_active_flag[:nu] = data["u_active_flag"]
        if nh > 0:
            tracker._h_r3_in_deg[:nh] = data["h_r3_in_deg"]
            tracker._h_r3_out_deg[:nh] = data["h_r3_out_deg"]
            tracker._h_events[:nh] = data["h_events"]
            tracker._h_distinct_users[:nh] = data["h_distinct_users"]
            tracker._h_active_dst_flag[:nh] = data["h_active_dst_flag"]
            tracker._h_active_src_flag[:nh] = data["h_active_src_flag"]

        tracker._active_users_sorted = list(data["active_users_sorted"])
        tracker._active_users_set = set(tracker._active_users_sorted)
        tracker._active_dst_hosts_sorted = list(data["active_dst_hosts_sorted"])
        tracker._active_dst_hosts_set = set(tracker._active_dst_hosts_sorted)
        tracker._active_src_hosts_sorted = list(data["active_src_hosts_sorted"])
        tracker._active_src_hosts_set = set(tracker._active_src_hosts_sorted)
        tracker._r3_in_degrees_map = dict(data["r3_in_degrees_map"])
        return tracker
