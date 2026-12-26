"""Relation-aware, edge-conditioned Graph Attention Network (GAT) for heterogeneous security graphs.

Implements Step 3.3.3 under Architectural Decision A10 and Decision D4:
- Custom relation-specific GATv2-style attention operators across 6 directed relations:
    R1: USER -> HOST (logon_to)
    R1_rev: HOST -> USER (logged_on_from)
    R2: USER -> HOST (originates_at)
    R2_rev: HOST -> USER (origin_of)
    R3: HOST -> HOST (communicates_with)
    R3_rev: HOST -> HOST (received_from)
- Multi-head attention architecture:
    Hidden dimension: 64.
    Two message-passing layers.
    Four attention heads (H=4), 16 dimensions per head (d_head=16).
    Layer 1: concatenate 4 heads to 64 dimensions (H * d_head = 64).
    Layer 2: average 4 heads to 16 dimensions, followed by explicit learned projection to 64
      dimensions.
- Edge-conditioned attention:
    Dynamic edge attributes (16-dim encoded) directly enter the unnormalized attention scoring:
        z_{ij, k}^{(r)} = W_{tgt, k}^{(r)} h_i + W_{src, k}^{(r)} h_j + W_{edge, k}^{(r)} e_{ij}
        alpha_{ij, k}^{(r)} = Softmax_{j in N_r(i)}(a_{r, k}^T LeakyReLU(z_{ij, k}^{(r)}))
- Inter-relation sum aggregation:
    m_v = sum_{r in R_in(v)} tilde{h}_{N_r(v)}
- Explicit learned residual / self-transformation applied exactly once per node type per layer:
    h_v^(l) = Dropout(LayerNorm(ReLU(W_self h_v^(l-1) + m_v^(l))))
- Inductive cold-start and zero-degree safety (no NaNs, no self-loops).
- Zero label access and strict causal score-before-update isolation.
- Compatible with HeteroGNNEventScorer and TripartiteEventScoringHead under Decision A10:
    S(e) = f(h_user, h_src_host, h_dst_host)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, HeteroConv

if TYPE_CHECKING:
    from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer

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
from graphsentinel.models.graphsage import transform_dynamic_edge_attributes


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate that tensor contains only finite numbers (no NaN or Inf)."""
    if tensor.numel() > 0:
        if torch.isnan(tensor).any():
            raise ValueError(f"Non-finite values (NaN) detected in {name}")
        if torch.isinf(tensor).any():
            raise ValueError(f"Non-finite values (Inf) detected in {name}")


class HeteroGATLayer(nn.Module):
    """Single heterogeneous GAT layer combining 6 relation-specific GATv2 operators.

    Encapsulates:
    - 6 independent relation-specific GATv2Conv convolutions with edge conditioning.
    - add_self_loops=False strictly enforced across all relations to preserve bipartite topology.
    - Inter-relation sum aggregation across incident incoming channels.
    - Layer 1: multi-head concatenation (H=4, d_head=16 -> 64 dimensions).
    - Layer 2: multi-head mean-pooling (H=4, d_head=16 -> 16 dimensions), followed by explicit
      projection to 64 dimensions.
    - Explicit learned residual self-projection applied strictly once per node type.
    - Layer normalization, ReLU activation, and dropout regularization.
    """

    def __init__(
        self,
        in_dim: int = 64,
        out_dim: int = 64,
        heads: int = 4,
        head_dim: int = 16,
        edge_embed_dim: int = 16,
        concat: bool = True,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if out_dim <= 0:
            raise ValueError(f"out_dim must be positive, got {out_dim}")
        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if edge_embed_dim <= 0:
            raise ValueError(f"edge_embed_dim must be positive, got {edge_embed_dim}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.head_dim = head_dim
        self.edge_embed_dim = edge_embed_dim
        self.concat = concat
        self.dropout_rate = dropout
        self.negative_slope = negative_slope

        # 6 distinct relation operators per layer
        convs: dict[tuple[str, str, str], GATv2Conv] = {}
        for rel in ALL_RELATIONS:
            convs[rel] = GATv2Conv(
                in_channels=(in_dim, in_dim),
                out_channels=head_dim,
                heads=heads,
                concat=concat,
                edge_dim=edge_embed_dim,
                add_self_loops=False,  # Strictly false for bipartite topological validity
                bias=False,  # Zero-degree nodes contribute strictly 0 to message sum
                dropout=dropout,
                negative_slope=negative_slope,
            )
        self.hetero_conv = HeteroConv(convs, aggr="sum")

        # In Layer 2 (concat=False), convs average heads to head_dim (16); project to out_dim (64)
        if not concat:
            self.head_proj: nn.ModuleDict | None = nn.ModuleDict({
                NODE_USER: nn.Linear(head_dim, out_dim, bias=False),
                NODE_HOST: nn.Linear(head_dim, out_dim, bias=False),
            })
        else:
            self.head_proj = None

        # Explicit learned residual self-projections per node type (applied once per layer)
        self.self_proj = nn.ModuleDict({
            NODE_USER: nn.Linear(in_dim, out_dim, bias=False),
            NODE_HOST: nn.Linear(in_dim, out_dim, bias=False),
        })

        # Layer normalization per node type
        self.layer_norm = nn.ModuleDict({
            NODE_USER: nn.LayerNorm(out_dim),
            NODE_HOST: nn.LayerNorm(out_dim),
        })

        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute one multi-relational GAT message-passing step.

        Equation:
            h_v^(l) = Dropout(LayerNorm(ReLU(W_self h_v^(l-1) + W_proj sum_r tilde{h}_{N_r(v)})))
        """
        for ntype, feat in x_dict.items():
            _validate_finite_tensor(feat, f"x_dict['{ntype}']")
            if feat.numel() > 0 and feat.size(-1) != self.in_dim:
                raise ValueError(
                    f"Expected input feature dim {self.in_dim} for node type '{ntype}', "
                    f"got {feat.size(-1)}"
                )

        # Run heterogeneous attention message passing across all 6 relations
        conv_out = self.hetero_conv(
            x_dict,
            edge_index_dict,
            edge_attr_dict=edge_attr_dict,
        )

        out_dict: dict[str, torch.Tensor] = {}
        raw_msg_dim = (self.heads * self.head_dim) if self.concat else self.head_dim

        for ntype in NODE_TYPES:
            h_prev = x_dict[ntype]
            n_nodes = h_prev.size(0)

            if n_nodes == 0:
                out_dict[ntype] = torch.empty(
                    (0, self.out_dim), dtype=torch.float32, device=h_prev.device
                )
                continue

            # Incoming message sum across all incident relations
            m_incoming = conv_out.get(
                ntype,
                torch.zeros(
                    (n_nodes, raw_msg_dim),
                    dtype=torch.float32,
                    device=h_prev.device,
                ),
            )

            # Project message representation if concat=False (Layer 2)
            if self.head_proj is not None:
                m_proj = self.head_proj[ntype](m_incoming)
            else:
                m_proj = m_incoming

            # Explicit self / root residual transformation
            h_self = self.self_proj[ntype](h_prev)

            # Combined update: LayerNorm(ReLU(W_self h_prev + m_proj))
            h_updated = self.layer_norm[ntype](self.act(h_self + m_proj))
            out_dict[ntype] = self.drop(h_updated)

        return out_dict

    def get_attention_weights(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]]:
        """Extract computed attention coefficients for each active relation.

        Returns:
            Dictionary mapping relation -> (edge_index, alpha) where alpha is (E, H).
        """
        att_dict: dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for rel in ALL_RELATIONS:
            if rel in self.hetero_conv.convs and rel in edge_index_dict:
                edge_index = edge_index_dict[rel]
                if edge_index.numel() > 0 and edge_index.size(1) > 0:
                    src_type, _, dst_type = rel
                    x_src = x_dict[src_type]
                    x_dst = x_dict[dst_type]
                    attr = edge_attr_dict.get(rel)
                    conv = self.hetero_conv.convs[rel]
                    _, (att_idx, alpha) = conv(
                        (x_src, x_dst),
                        edge_index,
                        edge_attr=attr,
                        return_attention_weights=True,
                    )
                    att_dict[rel] = (att_idx, alpha)
        return att_dict


class HeteroGAT(BaseHeteroGNN):
    """Relation-aware, edge-conditioned Graph Attention Network (GAT) encoder.

    Consumes CausalNeighborSubgraph and computes causal representations for USER and HOST entities.
    Compatible with HeteroGNNEventScorer and TripartiteEventScoringHead under Decision A10:
        S(e) = f(h_user, h_src_host, h_dst_host)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        head_dim: int = 16,
        user_feat_dim: int = NODE_FEATURE_DIM,
        host_feat_dim: int = NODE_FEATURE_DIM,
        edge_attr_dim: int = EDGE_FEATURE_DIM,
        edge_embed_dim: int = 16,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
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

        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if heads * head_dim != hidden_dim:
            raise ValueError(
                f"Multi-head dimension mismatch: heads ({heads}) * head_dim ({head_dim}) "
                f"= {heads * head_dim} != hidden_dim ({hidden_dim})"
            )

        self.heads = heads
        self.head_dim = head_dim
        self.negative_slope = negative_slope
        self.transform_edge_attr = transform_edge_attr
        self.edge_standardizer = edge_standardizer

        # Multi-layer relational GAT message-passing stack
        layers: list[HeteroGATLayer] = []
        for layer_idx in range(num_layers):
            # Final layer averages heads (concat=False);
            # intermediate layers concatenate (concat=True)
            is_final = layer_idx == (num_layers - 1)
            concat = not is_final
            layers.append(
                HeteroGATLayer(
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    heads=heads,
                    head_dim=head_dim,
                    edge_embed_dim=edge_embed_dim,
                    concat=concat,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )
        self.layers = nn.ModuleList(layers)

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

        # 3. Multi-hop heterogeneous attention message passing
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

    def get_attention_weights(
        self,
        subgraph: CausalNeighborSubgraph,
        layer_idx: int = 0,
    ) -> dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]]:
        """Extract attention weights for all active relations at a specific layer.

        Args:
            subgraph: Sampled causal neighborhood subgraph.
            layer_idx: Layer index (0 for Layer 1, 1 for Layer 2).

        Returns:
            Dictionary mapping relation tuple to (edge_index, attention_weights).
        """
        if not (0 <= layer_idx < len(self.layers)):
            raise IndexError(
                f"layer_idx {layer_idx} out of range [0, {len(self.layers) - 1}]"
            )

        subgraph_data = subgraph.subgraph_data
        x_dict_raw = {
            NODE_USER: subgraph_data[NODE_USER].x,
            NODE_HOST: subgraph_data[NODE_HOST].x,
        }
        h_dict = self.project_node_features(x_dict_raw)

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

        # Propagate up to target layer
        for i in range(layer_idx):
            h_dict = self.layers[i](
                x_dict=h_dict,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
            )

        target_layer: HeteroGATLayer = self.layers[layer_idx]
        return target_layer.get_attention_weights(
            x_dict=h_dict,
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
        )
