"""Relation-aware, edge-conditioned GraphSAGE for heterogeneous security graphs.

Implements Step 3.3.2 under Architectural Decision A10 and Decision D4:
- Custom PyTorch Geometric MessagePassing operator: EdgeConditionedSAGEConv
    m(j -> i, r) = W_neigh(r) h_j + W_edge(r) e_ij
    tilde{h}_{N_r(i)} = (1 / |N_r(i)|) * sum_{j in N_r(i)} m(j -> i, r)
- Relation-specific architecture: 6 distinct directed relation operators
    R1: USER -> HOST (logon_to)
    R1_rev: HOST -> USER (logged_on_from)
    R2: USER -> HOST (originates_at)
    R2_rev: HOST -> USER (origin_of)
    R3: HOST -> HOST (communicates_with)
    R3_rev: HOST -> HOST (received_from)
- Inter-relation sum aggregation: m_v = sum_{r in R_in(v)} tilde{h}_{N_r(v)}
- Learned explicit residual / self-transformation:
    h_v^(l) = Dropout(LayerNorm(ReLU(W_self h_v^(l-1) + m_v^(l))))
- Inductive cold-start and zero-degree safety (no NaNs, no self-loops).
- Zero label access and strict causal score-before-update isolation.
- Compatible with HeteroGNNEventScorer and TripartiteEventScoringHead under Decision A10:
    S(e) = f(h_user, h_src_host, h_dst_host)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, MessagePassing

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_TYPES,
    NODE_USER,
)
from graphsentinel.models.gnn_base import BaseHeteroGNN

if TYPE_CHECKING:
    from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer

SECONDS_PER_DAY: Final[float] = 86400.0


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate that tensor contains only finite numbers (no NaN or Inf)."""
    if tensor.numel() > 0:
        if torch.isnan(tensor).any():
            raise ValueError(f"Non-finite values (NaN) detected in {name}")
        if torch.isinf(tensor).any():
            raise ValueError(f"Non-finite values (Inf) detected in {name}")


def transform_dynamic_edge_attributes(
    edge_attr: torch.Tensor,
    query_time: float | None = None,
) -> torch.Tensor:
    """Transform raw dynamic edge attributes into causal, relative metrics.

    Raw attributes (from edge_history.py):
        Index 0: recurrence_count (int >= 1)
        Index 1: first_seen_time (absolute timestamp in seconds)
        Index 2: last_seen_time (absolute timestamp in seconds)
        Index 3: log_interval (log1p of elapsed seconds between occurrences)

    Causal Relative Transformation:
        Index 0: log1p(recurrence_count)
        Index 1: recency in elapsed days = max(0, (query_time - last_seen_time) / 86400.0)
        Index 2: lifespan in elapsed days = max(0, (last_seen_time - first_seen_time) / 86400.0)
        Index 3: log_interval (log-scaled seconds, invariant to absolute calendar time)

    If query_time is None, passes through edge_attr without mutation.
    Non-in-place: clones tensor to preserve source graph invariance.
    """
    if edge_attr.numel() == 0 or query_time is None:
        return edge_attr

    out = edge_attr.clone()

    # 0: log1p recurrence count
    out[:, 0] = torch.log1p(torch.clamp(edge_attr[:, 0], min=0.0))

    # 1: Recency in elapsed days relative to query_time
    last_seen = edge_attr[:, 2]
    valid_last = last_seen >= 0.0
    recency = torch.zeros_like(last_seen)
    recency[valid_last] = torch.clamp(
        (query_time - last_seen[valid_last]) / SECONDS_PER_DAY, min=0.0
    )
    out[:, 1] = recency

    # 2: Lifespan in elapsed days (last_seen - first_seen)
    first_seen = edge_attr[:, 1]
    valid_both = valid_last & (first_seen >= 0.0)
    lifespan = torch.zeros_like(first_seen)
    lifespan[valid_both] = torch.clamp(
        (last_seen[valid_both] - first_seen[valid_both]) / SECONDS_PER_DAY, min=0.0
    )
    out[:, 2] = lifespan

    # 3: log_interval is already log-scaled seconds, preserved as-is
    return out


class EdgeConditionedSAGEConv(MessagePassing):
    """Relation-aware edge-conditioned GraphSAGE message passing operator.

    Mathematical Formulation:
        For edge (j -> i) in relation r:
            m(j -> i, r) = W_neigh(r) h_j + W_edge(r) e_ij

        For destination node i:
            tilde{h}_{N_r(i)} = (1 / |N_r(i)|) * sum_{j in N_r(i)} m(j -> i, r)

        With learned self/root transformation:
            out_i = W_root(r) h_i + tilde{h}_{N_r(i)}  (if root_weight=True)
            out_i = tilde{h}_{N_r(i)}                  (if root_weight=False)

    Properties:
        - Bipartite source and destination dimensions supported: (in_channels_src, in_channels_dst).
        - Correct edge_index orientation: source j -> destination i.
        - True mean aggregation: divides by |N_r(i)| for each node i.
        - Zero-degree nodes receive exact root transformation (or zero if root_weight=False).
        - No self-loops are inserted; bipartite topologies remain preserved.
        - Non-in-place operations preserving input tensor integrity.
    """

    def __init__(
        self,
        in_channels: int | tuple[int, int],
        out_channels: int,
        edge_dim: int,
        root_weight: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__(aggr="mean", flow="source_to_target")

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.in_channels_src = in_channels[0]
        self.in_channels_dst = in_channels[1]
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.root_weight = root_weight

        # Learned linear projections
        self.lin_neigh = nn.Linear(self.in_channels_src, out_channels, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_channels, bias=False)

        if root_weight:
            self.lin_root = nn.Linear(self.in_channels_dst, out_channels, bias=bias)
        else:
            self.register_parameter("lin_root", None)

    def forward(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run edge-conditioned message passing.

        Args:
            x: Source and destination node embeddings.
               Either tuple of (x_src, x_dst) or single tensor if homogeneous.
            edge_index: Graph connectivity tensor of shape (2, E).
                        edge_index[0] = source nodes, edge_index[1] = destination nodes.
            edge_attr: Encoded edge attribute tensor of shape (E, edge_dim).

        Returns:
            Output representations for destination nodes of shape (N_dst, out_channels).
        """
        if isinstance(x, torch.Tensor):
            x_src = x_dst = x
        else:
            x_src, x_dst = x[0], x[1]

        _validate_finite_tensor(x_src, "x_src")
        _validate_finite_tensor(x_dst, "x_dst")

        if x_src.size(-1) != self.in_channels_src and x_src.numel() > 0:
            raise ValueError(
                f"Expected x_src feature dim {self.in_channels_src}, got {x_src.size(-1)}"
            )
        if x_dst.size(-1) != self.in_channels_dst and x_dst.numel() > 0:
            raise ValueError(
                f"Expected x_dst feature dim {self.in_channels_dst}, got {x_dst.size(-1)}"
            )

        n_dst = x_dst.size(0)

        # Compute learned self/root transformation
        h_root: torch.Tensor | None = None
        if self.root_weight and self.lin_root is not None:
            h_root = self.lin_root(x_dst)

        # Empty edges or zero destination nodes handling
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            if h_root is not None:
                return h_root
            return torch.zeros(
                (n_dst, self.out_channels), device=x_dst.device, dtype=x_dst.dtype
            )

        # Validate edge dimensions
        if edge_attr is not None:
            _validate_finite_tensor(edge_attr, "edge_attr")
            if edge_attr.size(-1) != self.edge_dim and edge_attr.numel() > 0:
                raise ValueError(
                    f"Expected edge_attr feature dim {self.edge_dim}, got {edge_attr.size(-1)}"
                )
            if edge_attr.size(0) != edge_index.size(1):
                raise ValueError(
                    f"Number of edge attributes ({edge_attr.size(0)}) != "
                    f"number of edges ({edge_index.size(1)})"
                )

        # Pre-project source node embeddings and edge attributes
        h_src = self.lin_neigh(x_src)
        e_proj = self.lin_edge(edge_attr) if edge_attr is not None else None

        # Propagate messages from source to destination
        out = self.propagate(
            edge_index,
            x=h_src,
            edge_proj=e_proj,
            size=(x_src.size(0), n_dst),
        )

        if h_root is not None:
            return out + h_root
        return out

    def message(
        self,
        x_j: torch.Tensor,
        edge_proj: torch.Tensor | None,
    ) -> torch.Tensor:
        """Construct edge-conditioned message: m = W_neigh h_j + W_edge e_ij."""
        if edge_proj is not None:
            return x_j + edge_proj
        return x_j


class HeteroGraphSAGELayer(nn.Module):
    """Single heterogeneous layer combining 6 relation-specific operators with residual skip."""

    def __init__(
        self,
        hidden_dim: int = 64,
        edge_embed_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_embed_dim = edge_embed_dim

        # 6 distinct relation operators per layer
        convs: dict[tuple[str, str, str], EdgeConditionedSAGEConv] = {}
        for rel in ALL_RELATIONS:
            convs[rel] = EdgeConditionedSAGEConv(
                in_channels=(hidden_dim, hidden_dim),
                out_channels=hidden_dim,
                edge_dim=edge_embed_dim,
                root_weight=False,  # Root handled explicitly via W_self residual projection
            )
        self.hetero_conv = HeteroConv(convs, aggr="sum")

        # Explicit learned residual self-projections per node type
        self.self_proj = nn.ModuleDict({
            NODE_USER: nn.Linear(hidden_dim, hidden_dim, bias=False),
            NODE_HOST: nn.Linear(hidden_dim, hidden_dim, bias=False),
        })

        # Layer normalization per node type
        self.layer_norm = nn.ModuleDict({
            NODE_USER: nn.LayerNorm(hidden_dim),
            NODE_HOST: nn.LayerNorm(hidden_dim),
        })

        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute one multi-relational GraphSAGE message-passing step.

        Equation:
            h_v^(l) = Dropout(LayerNorm(ReLU(W_self h_v^(l-1) + sum_r tilde{h}_{N_r(v)})))
        """
        # Run heterogeneous message passing across all 6 relations
        conv_out = self.hetero_conv(
            x_dict,
            edge_index_dict,
            edge_attr_dict=edge_attr_dict,
        )

        out_dict: dict[str, torch.Tensor] = {}

        for ntype in NODE_TYPES:
            h_prev = x_dict[ntype]
            n_nodes = h_prev.size(0)

            if n_nodes == 0:
                out_dict[ntype] = torch.empty(
                    (0, self.hidden_dim), dtype=torch.float32, device=h_prev.device
                )
                continue

            # Incoming message sum across all incident relations
            m_incoming = conv_out.get(
                ntype,
                torch.zeros((n_nodes, self.hidden_dim), dtype=torch.float32, device=h_prev.device),
            )

            # Explicit self / root residual transformation
            h_self = self.self_proj[ntype](h_prev)

            # Combined update: LayerNorm(ReLU(W_self h_prev + m_incoming))
            h_updated = self.layer_norm[ntype](self.act(h_self + m_incoming))
            out_dict[ntype] = self.drop(h_updated)

        return out_dict


class HeteroGraphSAGE(BaseHeteroGNN):
    """Relation-aware, edge-conditioned GraphSAGE encoder for temporal heterogeneous graphs.

    Consumes CausalNeighborSubgraph and computes causal representations for USER and HOST entities.
    Compatible with HeteroGNNEventScorer and TripartiteEventScoringHead under Decision A10:
        S(e) = f(h_user, h_src_host, h_dst_host)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        user_feat_dim: int = NODE_FEATURE_DIM,
        host_feat_dim: int = NODE_FEATURE_DIM,
        edge_attr_dim: int = EDGE_FEATURE_DIM,
        edge_embed_dim: int = 16,
        dropout: float = 0.1,
        transform_edge_attr: bool = True,
        edge_standardizer: EdgeFeatureStandardizer | None = None,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            user_feat_dim=user_feat_dim,
            host_feat_dim=host_feat_dim,
            edge_attr_dim=edge_attr_dim,
            edge_embed_dim=edge_embed_dim,
            dropout=dropout,
        )

        self.transform_edge_attr = transform_edge_attr
        self.edge_standardizer = edge_standardizer

        # Multi-layer relational message passing stack
        self.layers = nn.ModuleList([
            HeteroGraphSAGELayer(
                hidden_dim=hidden_dim,
                edge_embed_dim=edge_embed_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def encode_nodes(
        self,
        subgraph: CausalNeighborSubgraph,
    ) -> dict[str, torch.Tensor]:
        """Compute final inductive node representations for all sampled entities in subgraph.

        Returns:
            Dictionary mapping 'user' -> (N_u, hidden_dim) and 'host' -> (N_h, hidden_dim).
        """
        subgraph_data = subgraph.subgraph_data

        # 1. Project raw structural node features into shared hidden dimension
        x_dict_raw = {
            NODE_USER: subgraph_data[NODE_USER].x,
            NODE_HOST: subgraph_data[NODE_HOST].x,
        }
        h_dict = self.project_node_features(x_dict_raw)

        # 2. Extract, transform, and encode dynamic edge attributes
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor] = {}

        device = h_dict[NODE_USER].device

        for rel in ALL_RELATIONS:
            if rel in subgraph_data.edge_types:
                edge_index_dict[rel] = subgraph_data[rel].edge_index

                raw_attr = subgraph_data[rel].edge_attr
                if self.transform_edge_attr:
                    prepared_attr = transform_dynamic_edge_attributes(
                        raw_attr, query_time=subgraph.query_time
                    )
                else:
                    prepared_attr = raw_attr

                if self.edge_standardizer is not None:
                    prepared_attr = self.edge_standardizer.transform(
                        prepared_attr, relation=rel
                    )

                edge_attr_dict[rel] = self.encode_edge_attributes(prepared_attr)
            else:
                edge_index_dict[rel] = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_attr_dict[rel] = torch.empty(
                    (0, self.edge_embed_dim), dtype=torch.float32, device=device
                )

        # 3. Multi-hop heterogeneous message passing
        for layer in self.layers:
            h_dict = layer(
                x_dict=h_dict,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
            )

        return h_dict

    def forward(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute final event-level tripartite entity representations for batch events.

        Args:
            subgraph: Sampled causal neighborhood subgraph.
            user_indices: Optional local indices of event user entities.
            src_host_indices: Optional local indices of event source host entities.
            dst_host_indices: Optional local indices of event destination host entities.

        Returns:
            Tuple of (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim).
        """
        # Empty batch handling
        if subgraph.batch_size == 0:
            device = self.user_proj[0].weight.device
            empty = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
            return empty, empty, empty

        # Compute full inductive node embeddings
        h_dict = self.encode_nodes(subgraph)

        # Extract event tripartite representations under Decision A10
        return self.extract_event_embeddings(
            h_dict=h_dict,
            subgraph=subgraph,
            user_indices=user_indices,
            src_host_indices=src_host_indices,
            dst_host_indices=dst_host_indices,
        )
