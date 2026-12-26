"""Read-only causal historical subgraph extraction strictly prior to alert timestamps.

Guarantees:
- Never calls ``intern_user()`` or ``intern_host()``; entity resolution uses read-only
  ``lookup_user()`` / ``lookup_host()`` so ``tracker.indexer`` is never mutated.
- Enforces strict temporal causality ``t' < t_alert`` and D4 Test-partition exclusion
  ``[1036800, 1296000)``.
- Refuses or marks unavailable post-alert ``compact_mode=True`` trackers whose
  ``last_committed_time >= t_alert`` because compact storage cannot isolate retroactive
  ``G_<t_alert`` history from post-alert commits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    FORWARD_RELATIONS,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R2,
    REL_R3,
    REVERSE_RELATION_MAP,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME

_COLD_ATTRS: dict[str, Any] = {
    "historical": False,
    "count": 0,
    "first_seen": -1.0,
    "last_seen": -1.0,
    "log_interval": 0.0,
}


@dataclass(frozen=True)
class SubgraphEdgeEvidence:
    """Single canonical forward historical edge strictly prior to ``t_alert``."""

    relation: str
    rel_tuple: tuple[str, str, str]
    src_type: str
    src_entity: str
    dst_type: str
    dst_entity: str
    hop_distance: int
    traversed_relation: str
    recurrence_count: int
    first_seen: float
    last_seen: float
    age_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "rel_tuple": list(self.rel_tuple),
            "src_type": self.src_type,
            "src_entity": self.src_entity,
            "dst_type": self.dst_type,
            "dst_entity": self.dst_entity,
            "hop_distance": self.hop_distance,
            "traversed_relation": self.traversed_relation,
            "recurrence_count": self.recurrence_count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "age_seconds": round(self.age_seconds, 6),
        }


@dataclass(frozen=True)
class CausalSubgraphEvidence:
    """Structured causal context and bounded historical subgraph as-of ``t_alert``."""

    available: bool
    status: str
    reconstruction_mode: str
    as_of_strict_upper_bound: int
    tracker_last_committed_time: float | None = None
    tripartite_edge_history: dict[str, dict[str, Any]] = field(default_factory=dict)
    entity_structural_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    cold_start_flags: dict[str, bool] = field(default_factory=dict)
    max_hops: int = 1
    history_window_seconds: int | None = None
    max_edges: int = 50
    truncated: bool = False
    total_candidate_edges: int = 0
    edges: tuple[SubgraphEdgeEvidence, ...] = ()
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "available": self.available,
            "status": self.status,
            "reconstruction_mode": self.reconstruction_mode,
            "as_of_strict_upper_bound": self.as_of_strict_upper_bound,
            "tracker_last_committed_time": self.tracker_last_committed_time,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if not self.available:
            return payload

        payload["tripartite_edge_history"] = dict(self.tripartite_edge_history)
        payload["entity_structural_stats"] = dict(self.entity_structural_stats)
        payload["cold_start_flags"] = dict(self.cold_start_flags)
        payload["subgraph"] = {
            "max_hops": self.max_hops,
            "history_window_seconds": self.history_window_seconds,
            "max_edges": self.max_edges,
            "truncated": self.truncated,
            "total_candidate_edges": self.total_candidate_edges,
            "edges": [edge.to_dict() for edge in self.edges],
        }
        return payload


class CausalSubgraphExtractor:
    """Read-only extractor for bounded causal neighborhoods prior to an alert timestamp."""

    @staticmethod
    def _lookup_entity_name(tracker: TemporalGraphTracker, ntype: str, gid: int) -> str:
        if ntype == NODE_USER:
            return tracker.indexer.users.get_name(gid)
        if ntype == NODE_HOST:
            return tracker.indexer.hosts.get_name(gid)
        raise KeyError(f"Unsupported entity node type '{ntype}'.")

    @staticmethod
    def _validate_pre_alert_tracker(
        tracker: TemporalGraphTracker,
        t_alert: float,
    ) -> str | None:
        """Return unavailability reason if tracker cannot answer pre-t_alert queries safely."""
        if tracker.staged_event_count != 0:
            raise ValueError(
                "Cannot extract causal subgraph from tracker with uncommitted staged events."
            )
        if (
            tracker.compact_mode
            and tracker.last_committed_time >= 0.0
            and tracker.last_committed_time >= t_alert
        ):
            return (
                f"Post-alert compact tracker state (last_committed_time="
                f"{tracker.last_committed_time} >= alert_time={t_alert}) cannot isolate "
                "pre-update G_<t without bounded replay telemetry."
            )
        return None

    @staticmethod
    def _edge_attrs_dict(
        tracker: TemporalGraphTracker,
        rel: tuple[str, str, str],
        src_id: int | None,
        dst_id: int | None,
        t_alert: float,
    ) -> dict[str, Any]:
        if src_id is None or dst_id is None:
            return dict(_COLD_ATTRS)
        cnt, first_seen, last_seen, log_iv = tracker.edge_history.get_as_of(
            rel, src_id, dst_id, t_alert
        )
        if cnt <= 0:
            return dict(_COLD_ATTRS)
        if last_seen >= t_alert:
            raise ValueError(
                f"Causal violation: edge {rel} ({src_id}, {dst_id}) last_seen={last_seen} "
                f">= t_alert={t_alert}."
            )
        return {
            "historical": True,
            "count": int(cnt),
            "first_seen": float(first_seen),
            "last_seen": float(last_seen),
            "log_interval": round(float(log_iv), 6),
        }

    @classmethod
    def extract(
        cls,
        tracker: TemporalGraphTracker | None,
        alert: dict[str, Any],
        *,
        max_hops: int = 1,
        history_window_seconds: int | None = None,
        max_edges: int = 50,
        reconstruction_mode: str = "direct_pre_update_state",
        completeness_status: str = "complete",
    ) -> CausalSubgraphEvidence:
        """Extract causal tripartite stats and bounded pre-update subgraph without mutation."""
        if max_hops not in (1, 2):
            raise ValueError(f"max_hops must be 1 or 2, got {max_hops}.")
        if max_edges < 0:
            raise ValueError(f"max_edges must be non-negative, got {max_edges}.")
        if history_window_seconds is not None and history_window_seconds < 0:
            raise ValueError(
                f"history_window_seconds must be non-negative, got {history_window_seconds}."
            )

        t_int = int(alert["time"])
        if TEST_START_TIME <= t_int < TEST_END_TIME:
            raise ValueError(
                f"Test partition protection triggered during explanation extraction: "
                f"time={t_int} in [{TEST_START_TIME}, {TEST_END_TIME})."
            )
        t_alert = float(t_int)

        if tracker is None:
            return CausalSubgraphEvidence(
                available=False,
                status="unavailable_no_graph_state",
                reconstruction_mode=reconstruction_mode,
                as_of_strict_upper_bound=t_int,
                max_hops=max_hops,
                history_window_seconds=history_window_seconds,
                max_edges=max_edges,
                reason="No pre-alert TemporalGraphTracker or replay telemetry supplied.",
            )

        unavail_reason = cls._validate_pre_alert_tracker(tracker, t_alert)
        if unavail_reason is not None:
            return CausalSubgraphEvidence(
                available=False,
                status="unavailable_post_alert_compact_state",
                reconstruction_mode=reconstruction_mode,
                as_of_strict_upper_bound=t_int,
                tracker_last_committed_time=float(tracker.last_committed_time),
                max_hops=max_hops,
                history_window_seconds=history_window_seconds,
                max_edges=max_edges,
                reason=unavail_reason,
            )

        user_name = str(alert["src_user"])
        src_host_name = str(alert["src_computer"])
        dst_host_name = str(alert["dst_computer"])

        # Strict read-only lookups: never call intern_* during explanation extraction.
        u_id = tracker.indexer.lookup_user(user_name)
        s_id = tracker.indexer.lookup_host(src_host_name)
        d_id = tracker.indexer.lookup_host(dst_host_name)

        tripartite_history = {
            "R1_user_to_dst": cls._edge_attrs_dict(tracker, REL_R1, u_id, d_id, t_alert),
            "R2_user_to_src": cls._edge_attrs_dict(tracker, REL_R2, u_id, s_id, t_alert),
            "R3_src_to_dst": cls._edge_attrs_dict(tracker, REL_R3, s_id, d_id, t_alert),
        }

        u_stats = (
            tracker.get_user_structural_features(u_id)
            if u_id is not None
            else (0.0, 0.0, 0.0, 0.0)
        )
        s_stats = (
            tracker.get_host_structural_features(s_id)
            if s_id is not None
            else (0.0, 0.0, 0.0, 0.0)
        )
        d_stats = (
            tracker.get_host_structural_features(d_id)
            if d_id is not None
            else (0.0, 0.0, 0.0, 0.0)
        )
        entity_stats = {
            "user": {
                "in_degree": u_stats[0],
                "out_degree": u_stats[1],
                "total_events": u_stats[2],
                "distinct_hosts_contacted": u_stats[3],
            },
            "src_host": {
                "in_degree": s_stats[0],
                "out_degree": s_stats[1],
                "total_events": s_stats[2],
                "distinct_users_contacted": s_stats[3],
            },
            "dst_host": {
                "in_degree": d_stats[0],
                "out_degree": d_stats[1],
                "total_events": d_stats[2],
                "distinct_users_contacted": d_stats[3],
            },
        }
        cold_flags = {
            "user_unseen_pre_alert": u_id is None or int(u_stats[2]) == 0,
            "src_host_unseen_pre_alert": s_id is None or int(s_stats[2]) == 0,
            "dst_host_unseen_pre_alert": d_id is None or int(d_stats[2]) == 0,
        }

        # Read-only bounded BFS over all 6 directed relations strictly prior to t_alert.
        seed_nodes: list[tuple[str, int]] = []
        if u_id is not None:
            seed_nodes.append((NODE_USER, u_id))
        if s_id is not None:
            seed_nodes.append((NODE_HOST, s_id))
        if d_id is not None and d_id != s_id:
            seed_nodes.append((NODE_HOST, d_id))

        visited: set[tuple[str, int]] = set(seed_nodes)
        frontier: list[tuple[str, int]] = list(seed_nodes)
        seen_logical_edges: dict[tuple[tuple[str, str, str], int, int], SubgraphEdgeEvidence] = {}

        eh = tracker.edge_history
        is_compact = eh.compact_monotonic

        for hop in range(1, max_hops + 1):
            next_frontier_set: set[tuple[str, int]] = set()
            for node_type, node_gid in frontier:
                for rel in ALL_RELATIONS:
                    rel_src_type, rel_name, rel_dst_type = rel
                    if rel_src_type != node_type:
                        continue

                    if is_compact:
                        store, is_rev = eh.get_forward_store(rel)
                        fwd_rel = REVERSE_RELATION_MAP[rel] if is_rev else rel
                        neighbor_pairs = list(eh.iter_neighbor_entries(rel, node_gid))
                    else:
                        is_rev = rel not in FORWARD_RELATIONS
                        fwd_rel = REVERSE_RELATION_MAP[rel] if is_rev else rel
                        neighbor_pairs = [
                            (nbr_gid, -1) for nbr_gid in eh.iter_neighbor_ids(rel, node_gid)
                        ]

                    for nbr_gid, slot in neighbor_pairs:
                        fwd_src_gid = nbr_gid if is_rev else node_gid
                        fwd_dst_gid = node_gid if is_rev else nbr_gid
                        if is_compact:
                            cnt = int(store.count[slot])
                            if cnt <= 0:
                                continue
                            first_seen = float(store.first_seen[slot])
                            last_seen = float(store.last_seen[slot])
                        else:
                            cnt, first_seen, last_seen, _ = eh.get_as_of(
                                fwd_rel, fwd_src_gid, fwd_dst_gid, t_alert
                            )
                            if cnt <= 0:
                                continue

                        if not (math.isfinite(first_seen) and math.isfinite(last_seen)):
                            raise ValueError("Non-finite edge timestamp in tracker history.")
                        if last_seen >= t_alert:
                            raise ValueError(
                                f"Causal violation: neighbor edge {fwd_rel} has "
                                f"last_seen={last_seen} >= t_alert={t_alert}."
                            )
                        age = t_alert - last_seen
                        if (
                            history_window_seconds is not None
                            and age > float(history_window_seconds)
                        ):
                            continue

                        logical_key = (fwd_rel, fwd_src_gid, fwd_dst_gid)
                        if logical_key not in seen_logical_edges:
                            fwd_src_type, fwd_name, fwd_dst_type = fwd_rel
                            src_name = cls._lookup_entity_name(tracker, fwd_src_type, fwd_src_gid)
                            dst_name = cls._lookup_entity_name(tracker, fwd_dst_type, fwd_dst_gid)
                            seen_logical_edges[logical_key] = SubgraphEdgeEvidence(
                                relation=fwd_name,
                                rel_tuple=fwd_rel,
                                src_type=fwd_src_type,
                                src_entity=src_name,
                                dst_type=fwd_dst_type,
                                dst_entity=dst_name,
                                hop_distance=hop,
                                traversed_relation=rel_name,
                                recurrence_count=cnt,
                                first_seen=first_seen,
                                last_seen=last_seen,
                                age_seconds=age,
                            )

                        nbr_key = (rel_dst_type, nbr_gid)
                        if nbr_key not in visited:
                            visited.add(nbr_key)
                            next_frontier_set.add(nbr_key)

            frontier = sorted(next_frontier_set)
            if not frontier:
                break

        all_edges = sorted(
            seen_logical_edges.values(),
            key=lambda e: (
                e.hop_distance,
                -e.last_seen,
                e.relation,
                e.src_entity,
                e.dst_entity,
            ),
        )
        total_cand = len(all_edges)
        kept_edges = tuple(all_edges[:max_edges]) if max_edges > 0 else ()
        truncated = total_cand > len(kept_edges)

        return CausalSubgraphEvidence(
            available=True,
            status=completeness_status,
            reconstruction_mode=reconstruction_mode,
            as_of_strict_upper_bound=t_int,
            tracker_last_committed_time=float(tracker.last_committed_time),
            tripartite_edge_history=tripartite_history,
            entity_structural_stats=entity_stats,
            cold_start_flags=cold_flags,
            max_hops=max_hops,
            history_window_seconds=history_window_seconds,
            max_edges=max_edges,
            truncated=truncated,
            total_candidate_edges=total_cand,
            edges=kept_edges,
        )
