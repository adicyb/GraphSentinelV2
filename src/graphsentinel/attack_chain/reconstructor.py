"""Deterministic chronological attack-chain correlation over scored alerts.

Correlates suspicious authentication events using observable entity overlaps within bounded
chronological windows while explicitly refusing to assert confirmed lateral movement from
graph correlation alone:
- Every chain sets ``confirmation_status = "correlative_candidate_only"`` and
  ``is_confirmed_lateral_movement = False``.
- Supported link criteria: ``shared_user``, ``host_pivot_candidate``,
  ``shared_src_host``, ``shared_dst_host``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import graphsentinel.schema  # noqa: F401 - initialize schema before utils.chronological
from graphsentinel.utils.chronological import TEST_END_TIME, TEST_START_TIME

if TYPE_CHECKING:
    from graphsentinel.explainability.subgraph_extractor import CausalSubgraphEvidence


@dataclass(frozen=True)
class ChainLink:
    """Directed chronological correlation edge between two ordered alerts."""

    from_event_id: str
    to_event_id: str
    from_time: int
    to_time: int
    delta_t_seconds: int
    link_types: tuple[str, ...]
    shared_entities: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_event_id": self.from_event_id,
            "to_event_id": self.to_event_id,
            "from_time": self.from_time,
            "to_time": self.to_time,
            "delta_t_seconds": self.delta_t_seconds,
            "link_types": list(self.link_types),
            "shared_entities": {k: list(v) for k, v in self.shared_entities.items()},
        }


@dataclass(frozen=True)
class AttackChain:
    """Connected chronological sequence of correlated candidate alerts."""

    chain_id: str
    confirmation_status: str
    is_confirmed_lateral_movement: bool
    start_time: int
    end_time: int
    duration_seconds: int
    event_ids: tuple[str, ...]
    events: tuple[dict[str, Any], ...]
    links: tuple[ChainLink, ...]
    unique_users: tuple[str, ...]
    unique_hosts: tuple[str, ...]
    min_anomaly_score: float
    max_anomaly_score: float
    relationship_novelty_summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "confirmation_status": self.confirmation_status,
            "is_confirmed_lateral_movement": self.is_confirmed_lateral_movement,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": self.duration_seconds,
            "event_count": len(self.event_ids),
            "event_ids": list(self.event_ids),
            "events": [dict(e) for e in self.events],
            "links": [lnk.to_dict() for lnk in self.links],
            "unique_users": list(self.unique_users),
            "unique_hosts": list(self.unique_hosts),
            "min_anomaly_score": round(self.min_anomaly_score, 6),
            "max_anomaly_score": round(self.max_anomaly_score, 6),
            "relationship_novelty_summary": dict(self.relationship_novelty_summary),
        }


class AttackChainReconstructor:
    """Deterministic multi-alert chronological correlation reconstructor."""

    @staticmethod
    def _pair_links(
        earlier: dict[str, Any],
        later: dict[str, Any],
    ) -> tuple[tuple[str, ...], dict[str, list[str]]]:
        t1, t2 = int(earlier["time"]), int(later["time"])
        if t1 > t2:
            raise ValueError("Chronological pair order violated during chain link evaluation.")
        link_types: list[str] = []
        shared: dict[str, list[str]] = {}

        u1, u2 = str(earlier["src_user"]), str(later["src_user"])
        s1, s2 = str(earlier["src_computer"]), str(later["src_computer"])
        d1, d2 = str(earlier["dst_computer"]), str(later["dst_computer"])

        if u1 == u2:
            link_types.append("shared_user")
            shared["users"] = [u1]
        if d1 == s2:
            link_types.append("host_pivot_candidate")
            shared["pivot_hosts"] = [d1]
        if s1 == s2:
            link_types.append("shared_src_host")
            shared["src_hosts"] = [s1]
        if d1 == d2:
            link_types.append("shared_dst_host")
            shared["dst_hosts"] = [d1]

        return tuple(link_types), shared

    @classmethod
    def reconstruct(
        cls,
        alerts: Sequence[dict[str, Any]],
        *,
        chain_window_seconds: int = 3600,
        min_chain_len: int = 2,
        context_by_event_id: Mapping[str, CausalSubgraphEvidence] | None = None,
    ) -> list[AttackChain]:
        """Correlate chronologically ordered pre-Test alerts into candidate chains."""
        if chain_window_seconds < 0:
            raise ValueError(
                f"chain_window_seconds must be non-negative, got {chain_window_seconds}."
            )
        if min_chain_len < 1:
            raise ValueError(f"min_chain_len must be positive, got {min_chain_len}.")
        if not alerts:
            return []

        for rec in alerts:
            t_v = int(rec["time"])
            if TEST_START_TIME <= t_v < TEST_END_TIME:
                raise ValueError(
                    f"Test partition protection triggered in chain reconstruction: "
                    f"time={t_v} in [{TEST_START_TIME}, {TEST_END_TIME})."
                )

        ordered = sorted(
            alerts,
            key=lambda r: (
                int(r["time"]),
                str(r["src_user"]),
                str(r["src_computer"]),
                str(r["dst_computer"]),
                str(r["event_id"]),
                int(r.get("stream_seq", 0)),
            ),
        )
        n = len(ordered)
        adj: dict[int, set[int]] = defaultdict(set)
        edge_map: dict[tuple[int, int], ChainLink] = {}

        for i in range(n):
            ti = int(ordered[i]["time"])
            for j in range(i + 1, n):
                tj = int(ordered[j]["time"])
                delta_t = tj - ti
                if delta_t > chain_window_seconds:
                    break
                l_types, shared = cls._pair_links(ordered[i], ordered[j])
                if not l_types:
                    continue
                adj[i].add(j)
                adj[j].add(i)
                edge_map[(i, j)] = ChainLink(
                    from_event_id=str(ordered[i]["event_id"]),
                    to_event_id=str(ordered[j]["event_id"]),
                    from_time=ti,
                    to_time=tj,
                    delta_t_seconds=delta_t,
                    link_types=l_types,
                    shared_entities=shared,
                )

        visited: set[int] = set()
        raw_components: list[list[int]] = []
        for idx in range(n):
            if idx in visited:
                continue
            comp: list[int] = []
            stack = [idx]
            visited.add(idx)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            comp.sort()
            if len(comp) >= min_chain_len:
                raw_components.append(comp)

        chains: list[AttackChain] = []
        for c_num, comp in enumerate(raw_components, start=1):
            comp_events: list[dict[str, Any]] = []
            comp_ids: list[str] = []
            users: set[str] = set()
            hosts: set[str] = set()
            scores: list[float] = []
            nov_counts = {"first_seen_r1": 0, "repeated_r1": 0, "unknown_without_state": 0}

            comp_set = set(comp)
            for idx in comp:
                rec = ordered[idx]
                eid = str(rec["event_id"])
                t_val = int(rec["time"])
                comp_ids.append(eid)
                users.add(str(rec["src_user"]))
                hosts.add(str(rec["src_computer"]))
                hosts.add(str(rec["dst_computer"]))
                scores.append(float(rec["anomaly_score"]))

                r1_novelty = "unknown_without_state"
                ctx = context_by_event_id.get(eid) if context_by_event_id is not None else None
                if ctx is not None and ctx.available:
                    r1_hist = ctx.tripartite_edge_history.get("R1_user_to_dst", {})
                    if r1_hist.get("historical"):
                        r1_novelty = "repeated_r1"
                        nov_counts["repeated_r1"] += 1
                    else:
                        r1_novelty = "first_seen_r1"
                        nov_counts["first_seen_r1"] += 1
                else:
                    nov_counts["unknown_without_state"] += 1

                comp_events.append(
                    {
                        "event_id": eid,
                        "time": t_val,
                        "day_index": int(rec["day_index"]),
                        "src_user": str(rec["src_user"]),
                        "src_computer": str(rec["src_computer"]),
                        "dst_computer": str(rec["dst_computer"]),
                        "anomaly_score": float(rec["anomaly_score"]),
                        "rank": int(rec["rank"]),
                        "r1_relationship_status": r1_novelty,
                    }
                )

            comp_links = [
                edge_map[(u, v)]
                for (u, v) in sorted(edge_map.keys())
                if u in comp_set and v in comp_set
            ]
            t_start = int(ordered[comp[0]]["time"])
            t_end = int(ordered[comp[-1]]["time"])

            chains.append(
                AttackChain(
                    chain_id=f"chain_{c_num:04d}",
                    confirmation_status="correlative_candidate_only",
                    is_confirmed_lateral_movement=False,
                    start_time=t_start,
                    end_time=t_end,
                    duration_seconds=t_end - t_start,
                    event_ids=tuple(comp_ids),
                    events=tuple(comp_events),
                    links=tuple(comp_links),
                    unique_users=tuple(sorted(users)),
                    unique_hosts=tuple(sorted(hosts)),
                    min_anomaly_score=min(scores),
                    max_anomaly_score=max(scores),
                    relationship_novelty_summary=nov_counts,
                )
            )

        return chains
