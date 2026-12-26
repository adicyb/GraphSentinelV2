"""Heterogeneous PyTorch Geometric graph builder.

Transforms active graph state from TemporalGraphTracker into
torch_geometric.data.HeteroData snapshots under the approved A10 schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph.schema import (
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.graph.temporal_tracker import (
    TemporalGraphTracker,
    validate_finite_timestamp,
)


@dataclass(frozen=True)
class SnapshotProvenanceContext:
    """Immutable evaluation provenance context for a causal graph snapshot."""

    tracker_instance_id: str
    snapshot_time: float
    last_committed_time: float
    committed_generation: int


@dataclass(frozen=True)
class SnapshotBundle:
    """Immutable bundle pairing a HeteroData graph snapshot with its provenance context."""

    graph: HeteroData
    provenance: SnapshotProvenanceContext

    def __getitem__(self, key: Any) -> Any:
        return self.graph[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph, name)

    def __contains__(self, key: Any) -> bool:
        return key in self.graph


class HeteroGraphBuilder:
    """Constructs PyG HeteroData objects from TemporalGraphTracker state."""

    def __init__(self, tracker: TemporalGraphTracker) -> None:
        self.tracker = tracker

    def build_as_of(
        self,
        t: float,
        include_reverse: bool = True,
        device: torch.device | str = "cpu",
    ) -> SnapshotBundle:
        """Construct a HeteroData snapshot representing graph state strictly as-of t (t' < t).

        Args:
            t: Query timestamp. Only edges occurring strictly prior to t are included.
            include_reverse: Whether to instantiate explicit reverse relations
                (R1_rev, R2_rev, R3_rev) for bidirectional message passing.
            device: Target torch device ('cpu' or 'cuda').

        Returns:
            SnapshotBundle containing torch_geometric.data.HeteroData instance with typed
            nodes, edges, as-of attributes, and immutable provenance context.
        """
        valid_t = validate_finite_timestamp(t)
        data = HeteroData()

        num_users = self.tracker.indexer.num_users
        num_hosts = self.tracker.indexer.num_hosts

        # 1. Construct User and Host Node Feature Tensors
        # Node features contain pure structural dynamics (dim 4, excluding shortcuts)
        user_feat = torch.zeros((num_users, NODE_FEATURE_DIM), dtype=torch.float32)
        for u_id in range(num_users):
            user_feat[u_id] = torch.tensor(
                self.tracker.get_user_structural_features(u_id),
                dtype=torch.float32,
            )

        host_feat = torch.zeros((num_hosts, NODE_FEATURE_DIM), dtype=torch.float32)
        for h_id in range(num_hosts):
            host_feat[h_id] = torch.tensor(
                self.tracker.get_host_structural_features(h_id),
                dtype=torch.float32,
            )

        data[NODE_USER].x = user_feat.to(device)
        data[NODE_USER].node_id = torch.arange(num_users, dtype=torch.long, device=device)

        data[NODE_HOST].x = host_feat.to(device)
        data[NODE_HOST].node_id = torch.arange(num_hosts, dtype=torch.long, device=device)

        # 2. Extract Forward Edges and As-Of Attributes
        r1_pairs, r1_attrs = self.tracker.edge_history.get_active_edges_as_of(REL_R1, valid_t)
        r2_pairs, r2_attrs = self.tracker.edge_history.get_active_edges_as_of(REL_R2, valid_t)
        r3_pairs, r3_attrs = self.tracker.edge_history.get_active_edges_as_of(REL_R3, valid_t)

        # Helper to convert pair and attribute lists into sorted PyG tensors
        def _to_edge_tensors(
            pairs: list[tuple[int, int]],
            attrs: list[tuple[int, float, float, float]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not pairs:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_attr = torch.empty((0, 4), dtype=torch.float32, device=device)
                return edge_index, edge_attr

            src = [p[0] for p in pairs]
            dst = [p[1] for p in pairs]
            edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
            edge_attr = torch.tensor(attrs, dtype=torch.float32, device=device)
            return edge_index, edge_attr

        r1_idx, r1_attr = _to_edge_tensors(r1_pairs, r1_attrs)
        r2_idx, r2_attr = _to_edge_tensors(r2_pairs, r2_attrs)
        r3_idx, r3_attr = _to_edge_tensors(r3_pairs, r3_attrs)

        data[REL_R1].edge_index = r1_idx
        data[REL_R1].edge_attr = r1_attr

        data[REL_R2].edge_index = r2_idx
        data[REL_R2].edge_attr = r2_attr

        data[REL_R3].edge_index = r3_idx
        data[REL_R3].edge_attr = r3_attr

        # 3. Construct Explicit Reverse Relations for Bidirectional Message Passing
        if include_reverse:
            # Reverse R1: (host, logged_on_from, user)
            if r1_idx.size(1) > 0:
                data[REL_R1_REV].edge_index = torch.stack([r1_idx[1], r1_idx[0]], dim=0)
                data[REL_R1_REV].edge_attr = r1_attr
            else:
                data[REL_R1_REV].edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                data[REL_R1_REV].edge_attr = torch.empty((0, 4), dtype=torch.float32, device=device)

            # Reverse R2: (host, origin_of, user)
            if r2_idx.size(1) > 0:
                data[REL_R2_REV].edge_index = torch.stack([r2_idx[1], r2_idx[0]], dim=0)
                data[REL_R2_REV].edge_attr = r2_attr
            else:
                data[REL_R2_REV].edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                data[REL_R2_REV].edge_attr = torch.empty((0, 4), dtype=torch.float32, device=device)

            # Reverse R3: (host, received_from, host)
            if r3_idx.size(1) > 0:
                data[REL_R3_REV].edge_index = torch.stack([r3_idx[1], r3_idx[0]], dim=0)
                data[REL_R3_REV].edge_attr = r3_attr
            else:
                data[REL_R3_REV].edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                data[REL_R3_REV].edge_attr = torch.empty((0, 4), dtype=torch.float32, device=device)

        # Attach provenance attributes to HeteroData instance
        data.snapshot_time = valid_t
        data.tracker_instance_id = self.tracker.tracker_instance_id
        data.committed_generation = int(self.tracker.committed_generation)
        data.last_committed_time = float(self.tracker.last_committed_time)

        provenance = SnapshotProvenanceContext(
            tracker_instance_id=self.tracker.tracker_instance_id,
            snapshot_time=valid_t,
            last_committed_time=float(self.tracker.last_committed_time),
            committed_generation=int(self.tracker.committed_generation),
        )

        return SnapshotBundle(graph=data, provenance=provenance)
