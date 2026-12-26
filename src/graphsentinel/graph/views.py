"""Heterogeneous and homogeneous graph views and event-conditioned tripartite scoring contexts.

Implements Architectural Decision A10 and Step 3.2.1:
- R3-only homogeneous HOST interaction graph view: get_r3_view
- R1-only bipartite USER-HOST credential logon graph view: get_r1_view
- Full tripartite heterogeneous graph view: get_full_hetero_view
- Homogeneous PyG Data converter for HOST interactions: hetero_to_homogeneous_r3
- Event-conditioned R1S tripartite scoring context extractor: get_r1s_context

All views enforce strict source graph immutability via independent cloned tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data, HeteroData

from graphsentinel.graph.builder import SnapshotBundle, SnapshotProvenanceContext
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.graph.temporal_tracker import EventGraphContext


def _extract_graph(
    data: HeteroData | SnapshotBundle,
) -> tuple[HeteroData, SnapshotProvenanceContext | None]:
    """Extract HeteroData instance and optional SnapshotProvenanceContext from bundle or graph."""
    if isinstance(data, SnapshotBundle):
        return data.graph, data.provenance
    provenance = getattr(data, "provenance", None)
    return data, provenance


def _copy_metadata(
    src: HeteroData,
    dst: HeteroData | Data,
    provenance: SnapshotProvenanceContext | None = None,
) -> None:
    """Preserve snapshot provenance metadata attributes on destination graph without mutation."""
    for attr in (
        "snapshot_time",
        "tracker_instance_id",
        "committed_generation",
        "last_committed_time",
    ):
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))
    if provenance is not None:
        dst.provenance = provenance
    elif hasattr(src, "provenance"):
        dst.provenance = src.provenance


def _safe_gather_node_features(
    node_x: torch.Tensor,
    ids: torch.Tensor,
    feature_dim: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Gather node features by ID, assigning zero feature vectors to cold-start entities.

    Enforces strict ID validation:
    - Non-integer tensors raise TypeError.
    - Negative entity IDs raise ValueError.
    - Legitimate cold-start IDs (>= num_nodes) receive zero feature vectors.
    """
    if ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise TypeError(f"Entity IDs must be an integer tensor; received dtype {ids.dtype}")

    if (ids < 0).any():
        raise ValueError(
            f"Entity IDs must be non-negative integers; found negative ID in {ids.tolist()}"
        )

    # Convert valid integer IDs to torch.long for consistent PyTorch positional indexing
    long_ids = ids.to(torch.long)
    num_nodes = node_x.size(0)
    if long_ids.numel() == 0:
        return torch.empty((0, feature_dim), dtype=torch.float32, device=device)

    if (long_ids < num_nodes).all():
        return node_x[long_ids].to(device)

    out = torch.zeros((long_ids.size(0), feature_dim), dtype=torch.float32, device=device)
    valid_mask = long_ids < num_nodes
    if valid_mask.any():
        valid_indices = torch.nonzero(valid_mask, as_tuple=True)[0]
        out[valid_indices] = node_x[long_ids[valid_indices]].to(device)
    return out


@dataclass(frozen=True)
class R1SContextBatch:
    """Consolidated tensor batch for event-conditioned tripartite scoring.

    Preserves Decision A10: S(e) = f(h_user, h_src_host, h_dst_host).
    R1S is an event-conditioned tripartite context, not an ordinary pairwise graph edge.
    The downstream scoring head consumes strictly the three learned entity embeddings.
    Historical edge attributes are excluded from this scoring context to prevent direct
    injection into the scoring head; they remain available within the graph snapshot
    for relation-aware GNN message-passing layers.
    """

    user_ids: torch.Tensor  # [B], dtype=torch.long
    src_host_ids: torch.Tensor  # [B], dtype=torch.long
    dst_host_ids: torch.Tensor  # [B], dtype=torch.long
    user_feats: torch.Tensor  # [B, NODE_FEATURE_DIM], dtype=torch.float32
    src_host_feats: torch.Tensor  # [B, NODE_FEATURE_DIM], dtype=torch.float32
    dst_host_feats: torch.Tensor  # [B, NODE_FEATURE_DIM], dtype=torch.float32

    # Aliases for R1SContext compatibility:
    @property
    def user_indices(self) -> torch.Tensor:
        """Alias for user_ids."""
        return self.user_ids

    @property
    def src_host_indices(self) -> torch.Tensor:
        """Alias for src_host_ids."""
        return self.src_host_ids

    @property
    def dst_host_indices(self) -> torch.Tensor:
        """Alias for dst_host_ids."""
        return self.dst_host_ids

    @property
    def user_features(self) -> torch.Tensor:
        """Alias for user_feats."""
        return self.user_feats

    @property
    def src_host_features(self) -> torch.Tensor:
        """Alias for src_host_feats."""
        return self.src_host_feats

    @property
    def dst_host_features(self) -> torch.Tensor:
        """Alias for dst_host_feats."""
        return self.dst_host_feats


R1SContext = R1SContextBatch


@dataclass(frozen=True)
class EventAuxiliaryAttributes:
    """Auxiliary event-conditioned historical edge attributes for baselines and diagnostics.

    Decoupled from R1SContextBatch per Decision A10: S(e) = f(h_user, h_src_host, h_dst_host).
    These attributes are strictly for classical baselines (e.g. FirstSeenEdge) or
    diagnostic analysis. They are NOT consumed by the GNN event-scoring head.
    """

    r1_attrs: torch.Tensor  # [B, EDGE_FEATURE_DIM], dtype=torch.float32
    r2_attrs: torch.Tensor  # [B, EDGE_FEATURE_DIM], dtype=torch.float32
    r3_attrs: torch.Tensor  # [B, EDGE_FEATURE_DIM], dtype=torch.float32

    @property
    def r1_edge_attrs(self) -> torch.Tensor:
        """Alias for r1_attrs."""
        return self.r1_attrs

    @property
    def r2_edge_attrs(self) -> torch.Tensor:
        """Alias for r2_attrs."""
        return self.r2_attrs

    @property
    def r3_edge_attrs(self) -> torch.Tensor:
        """Alias for r3_attrs."""
        return self.r3_attrs


def get_event_auxiliary_attributes(
    events: list[EventGraphContext] | None = None,
    contexts: list[EventGraphContext] | None = None,
    device: torch.device | str = "cpu",
) -> EventAuxiliaryAttributes:
    """Extract auxiliary historical edge attributes for baselines or diagnostic analysis.

    Strictly decoupled from event scoring per Decision A10.

    Args:
        events: List of EventGraphContext objects.
        contexts: Optional alias for `events`.
        device: Target tensor device.

    Returns:
        EventAuxiliaryAttributes holding r1_attrs, r2_attrs, r3_attrs.
    """
    event_list = events if events is not None else (contexts if contexts is not None else [])
    if not event_list:
        return EventAuxiliaryAttributes(
            r1_attrs=torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32, device=device),
            r2_attrs=torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32, device=device),
            r3_attrs=torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32, device=device),
        )
    return EventAuxiliaryAttributes(
        r1_attrs=torch.tensor(
            [ctx.r1_attrs for ctx in event_list], dtype=torch.float32, device=device
        ),
        r2_attrs=torch.tensor(
            [ctx.r2_attrs for ctx in event_list], dtype=torch.float32, device=device
        ),
        r3_attrs=torch.tensor(
            [ctx.r3_attrs for ctx in event_list], dtype=torch.float32, device=device
        ),
    )


def get_r3_view(data: HeteroData | SnapshotBundle) -> HeteroData:
    """Extract homogeneous HOST -> HOST interaction graph (R3 forward & R3 reverse).

    Retains strictly HOST nodes and REL_R3 / REL_R3_REV relations.
    Excludes USER nodes and REL_R1 / REL_R2 relations.
    Preserves node features, edge attributes, and provenance metadata without mutating source.

    Args:
        data: HeteroData snapshot or SnapshotBundle.

    Returns:
        HeteroData containing only HOST nodes and R3/R3_rev edge stores.
    """
    hdata, prov = _extract_graph(data)
    if NODE_HOST not in hdata.node_types:
        raise KeyError(f"Graph does not contain node type '{NODE_HOST}'")
    if REL_R3 not in hdata.edge_types:
        raise KeyError(f"Graph does not contain relation type '{REL_R3}'")

    view = HeteroData()
    view[NODE_HOST].x = hdata[NODE_HOST].x.clone()
    if hasattr(hdata[NODE_HOST], "node_id"):
        view[NODE_HOST].node_id = hdata[NODE_HOST].node_id.clone()

    view[REL_R3].edge_index = hdata[REL_R3].edge_index.clone()
    view[REL_R3].edge_attr = hdata[REL_R3].edge_attr.clone()

    if REL_R3_REV in hdata.edge_types:
        view[REL_R3_REV].edge_index = hdata[REL_R3_REV].edge_index.clone()
        view[REL_R3_REV].edge_attr = hdata[REL_R3_REV].edge_attr.clone()

    _copy_metadata(hdata, view, prov)
    return view


def get_r1_view(data: HeteroData | SnapshotBundle) -> HeteroData:
    """Extract bipartite USER -> HOST credential logon graph (R1 forward & R1 reverse).

    Retains USER and HOST node types and REL_R1 / REL_R1_REV relations.
    Excludes REL_R2 and REL_R3 relations.
    Preserves node features, edge attributes, and provenance metadata without mutating source.

    Args:
        data: HeteroData snapshot or SnapshotBundle.

    Returns:
        HeteroData containing USER and HOST nodes and R1/R1_rev edge stores.
    """
    hdata, prov = _extract_graph(data)
    if NODE_USER not in hdata.node_types or NODE_HOST not in hdata.node_types:
        raise KeyError(f"Graph must contain both '{NODE_USER}' and '{NODE_HOST}' node types")
    if REL_R1 not in hdata.edge_types:
        raise KeyError(f"Graph does not contain relation type '{REL_R1}'")

    view = HeteroData()
    view[NODE_USER].x = hdata[NODE_USER].x.clone()
    if hasattr(hdata[NODE_USER], "node_id"):
        view[NODE_USER].node_id = hdata[NODE_USER].node_id.clone()

    view[NODE_HOST].x = hdata[NODE_HOST].x.clone()
    if hasattr(hdata[NODE_HOST], "node_id"):
        view[NODE_HOST].node_id = hdata[NODE_HOST].node_id.clone()

    view[REL_R1].edge_index = hdata[REL_R1].edge_index.clone()
    view[REL_R1].edge_attr = hdata[REL_R1].edge_attr.clone()

    if REL_R1_REV in hdata.edge_types:
        view[REL_R1_REV].edge_index = hdata[REL_R1_REV].edge_index.clone()
        view[REL_R1_REV].edge_attr = hdata[REL_R1_REV].edge_attr.clone()

    _copy_metadata(hdata, view, prov)
    return view


def get_full_hetero_view(data: HeteroData | SnapshotBundle) -> HeteroData:
    """Extract full tripartite heterogeneous interaction graph (R1, R2, R3 forward and reverse).

    Retains USER and HOST node types and all six canonical relations.
    Preserves graph structure and relevant tensors without mutating source.

    Args:
        data: HeteroData snapshot or SnapshotBundle.

    Returns:
        HeteroData containing all node types and all forward and reverse relations.
    """
    hdata, prov = _extract_graph(data)
    view = HeteroData()

    for ntype in (NODE_USER, NODE_HOST):
        if ntype in hdata.node_types:
            view[ntype].x = hdata[ntype].x.clone()
            if hasattr(hdata[ntype], "node_id"):
                view[ntype].node_id = hdata[ntype].node_id.clone()

    for rel in ALL_RELATIONS:
        if rel in hdata.edge_types:
            view[rel].edge_index = hdata[rel].edge_index.clone()
            view[rel].edge_attr = hdata[rel].edge_attr.clone()

    _copy_metadata(hdata, view, prov)
    return view


def hetero_to_homogeneous_r3(
    data: HeteroData | SnapshotBundle,
    include_reverse: bool = True,
) -> Data:
    """Convert R3-only HOST graph to PyTorch Geometric Data representation.

    Preserves node features, edge indices, edge attributes, and provenance metadata.
    Ensures resulting tensors have consistent dimensions on the HOST entity space.
    Does not include USER nodes or REL_R1/REL_R2 relations.

    Args:
        data: HeteroData snapshot or SnapshotBundle containing HOST nodes and REL_R3.
        include_reverse: Whether to unify forward REL_R3 and reverse REL_R3_REV edges.

    Returns:
        torch_geometric.data.Data instance with unified tensors.
    """
    hdata, prov = _extract_graph(data)
    if NODE_HOST not in hdata.node_types:
        raise KeyError(f"Graph does not contain node type '{NODE_HOST}'")
    if REL_R3 not in hdata.edge_types:
        raise KeyError(f"Graph does not contain relation type '{REL_R3}'")

    host_x = hdata[NODE_HOST].x.clone()
    num_hosts = host_x.size(0)

    r3_idx = hdata[REL_R3].edge_index.clone()
    r3_attr = hdata[REL_R3].edge_attr.clone()

    if (
        include_reverse
        and REL_R3_REV in hdata.edge_types
        and hdata[REL_R3_REV].edge_index.size(1) > 0
    ):
        rev_idx = hdata[REL_R3_REV].edge_index.clone()
        rev_attr = hdata[REL_R3_REV].edge_attr.clone()
        edge_index = torch.cat([r3_idx, rev_idx], dim=1)
        edge_attr = torch.cat([r3_attr, rev_attr], dim=0)
        edge_type = torch.cat(
            [
                torch.zeros(r3_idx.size(1), dtype=torch.long, device=host_x.device),
                torch.ones(rev_idx.size(1), dtype=torch.long, device=host_x.device),
            ],
            dim=0,
        )
    else:
        edge_index = r3_idx
        edge_attr = r3_attr
        edge_type = torch.zeros(r3_idx.size(1), dtype=torch.long, device=host_x.device)

    data_homo = Data(
        x=host_x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type,
    )
    if hasattr(hdata[NODE_HOST], "node_id"):
        data_homo.node_id = hdata[NODE_HOST].node_id.clone()
    data_homo.num_nodes = num_hosts

    _copy_metadata(hdata, data_homo, prov)
    return data_homo


def get_r1s_context(
    data: HeteroData | SnapshotBundle,
    events: list[EventGraphContext] | None = None,
    contexts: list[EventGraphContext] | None = None,
    device: torch.device | str = "cpu",
) -> R1SContextBatch:
    """Extract consolidated tripartite scoring tensors from graph snapshot and event contexts.

    Preserves Decision A10: S(e) = f(h_user, h_src_host, h_dst_host).
    R1S is an event-conditioned tripartite context, not an ordinary pairwise graph edge.
    The downstream scoring head consumes strictly the three learned entity embeddings.
    Historical edge attributes are excluded from this scoring context to prevent direct
    injection into the scoring head; they remain available within the graph snapshot
    for relation-aware GNN message-passing layers.

    Args:
        data: HeteroData snapshot or SnapshotBundle built as-of t.
        events: List of EventGraphContext objects (supplies entity IDs).
        contexts: Optional alias for `events`.
        device: Target tensor device.

    Returns:
        R1SContextBatch containing tripartite entity node feature tensors and IDs.
    """
    event_list = events if events is not None else (contexts if contexts is not None else [])
    hdata, _ = _extract_graph(data)

    if not event_list:
        return R1SContextBatch(
            user_ids=torch.empty((0,), dtype=torch.long, device=device),
            src_host_ids=torch.empty((0,), dtype=torch.long, device=device),
            dst_host_ids=torch.empty((0,), dtype=torch.long, device=device),
            user_feats=torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32, device=device),
            src_host_feats=torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32, device=device),
            dst_host_feats=torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32, device=device),
        )

    user_ids = torch.tensor([ctx.user_id for ctx in event_list], dtype=torch.long, device=device)
    src_host_ids = torch.tensor(
        [ctx.src_host_id for ctx in event_list], dtype=torch.long, device=device
    )
    dst_host_ids = torch.tensor(
        [ctx.dst_host_id for ctx in event_list], dtype=torch.long, device=device
    )

    user_x = (
        hdata[NODE_USER].x
        if NODE_USER in hdata.node_types
        else torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32)
    )
    host_x = (
        hdata[NODE_HOST].x
        if NODE_HOST in hdata.node_types
        else torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32)
    )

    user_feats = _safe_gather_node_features(user_x, user_ids, NODE_FEATURE_DIM, device)
    src_host_feats = _safe_gather_node_features(host_x, src_host_ids, NODE_FEATURE_DIM, device)
    dst_host_feats = _safe_gather_node_features(host_x, dst_host_ids, NODE_FEATURE_DIM, device)

    return R1SContextBatch(
        user_ids=user_ids,
        src_host_ids=src_host_ids,
        dst_host_ids=dst_host_ids,
        user_feats=user_feats,
        src_host_feats=src_host_feats,
        dst_host_feats=dst_host_feats,
    )
