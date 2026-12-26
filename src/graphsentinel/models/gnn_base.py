"""Shared heterogeneous Graph Neural Network foundation and scoring abstractions.

Implements Step 3.3.1 under Architectural Decision A10:
- S(e) = f(h_user, h_src_host, h_dst_host)
- BaseHeteroGNN: Common USER and HOST feature projections, LayerNorm, dropout,
  dynamic edge attribute encoder, empty batch handling, and cold-start support.
- TripartiteEventScoringHead: Dedicated event-level scoring network taking strictly
  three entity representations [h_user || h_src_host || h_dst_host] -> S(e).
  Strictly rejects edge attributes, labels, relation identifiers, or auxiliary attributes.
- HeteroGNNEventScorer: Modular model composer uniting encoder and scoring head.
- Zero label access across all model components.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.graph.schema import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
)


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate that tensor contains only finite numbers (no NaN or Inf)."""
    if tensor.numel() > 0:
        if torch.isnan(tensor).any():
            raise ValueError(f"Non-finite values (NaN) detected in {name}")
        if torch.isinf(tensor).any():
            raise ValueError(f"Non-finite values (Inf) detected in {name}")


class BaseHeteroGNN(nn.Module, ABC):
    """Abstract base class for relation-aware heterogeneous GNN encoders.

    Provides common model infrastructure:
    - Type-specific linear projections for USER and HOST entities into a shared hidden dimension.
    - Layer normalization and dropout regularization.
    - Common dynamic edge-attribute encoding interface.
    - Bounded empty-batch handling returning valid empty tensors.
    - Inductive cold-start support (zero vectors produce valid, normalized representations).
    - Strict score-before-update decoupling under Decision A10.
    - Zero label access.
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
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if user_feat_dim <= 0:
            raise ValueError(f"user_feat_dim must be positive, got {user_feat_dim}")
        if host_feat_dim <= 0:
            raise ValueError(f"host_feat_dim must be positive, got {host_feat_dim}")
        if edge_attr_dim <= 0:
            raise ValueError(f"edge_attr_dim must be positive, got {edge_attr_dim}")
        if edge_embed_dim <= 0:
            raise ValueError(f"edge_embed_dim must be positive, got {edge_embed_dim}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.user_feat_dim = user_feat_dim
        self.host_feat_dim = host_feat_dim
        self.edge_attr_dim = edge_attr_dim
        self.edge_embed_dim = edge_embed_dim
        self.dropout_rate = dropout

        # Type-specific linear projections into shared hidden dimension
        self.user_proj = nn.Sequential(
            nn.Linear(user_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.host_proj = nn.Sequential(
            nn.Linear(host_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        # Dynamic edge-attribute encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_attr_dim, edge_embed_dim),
            nn.ReLU(),
            nn.LayerNorm(edge_embed_dim),
            nn.Dropout(dropout),
        )

    def project_node_features(
        self,
        x_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Project raw structural node features into common hidden representation space.

        Args:
            x_dict: Dictionary mapping node type (e.g. "user", "host") to feature tensor.

        Returns:
            Dictionary mapping node type to projected representations of shape (N, hidden_dim).
        """
        out: dict[str, torch.Tensor] = {}

        for ntype, feat in x_dict.items():
            if not isinstance(feat, torch.Tensor):
                raise TypeError(
                    f"Node features for '{ntype}' must be a torch.Tensor, got {type(feat).__name__}"
                )
            _validate_finite_tensor(feat, f"node features for '{ntype}'")

            if ntype == NODE_USER:
                if feat.size(-1) != self.user_feat_dim and feat.numel() > 0:
                    raise ValueError(
                        f"Expected user feature dim {self.user_feat_dim}, got {feat.size(-1)}"
                    )
                if feat.numel() == 0:
                    out[ntype] = torch.empty(
                        (0, self.hidden_dim), dtype=torch.float32, device=feat.device
                    )
                else:
                    out[ntype] = self.user_proj(feat)
            elif ntype == NODE_HOST:
                if feat.size(-1) != self.host_feat_dim and feat.numel() > 0:
                    raise ValueError(
                        f"Expected host feature dim {self.host_feat_dim}, got {feat.size(-1)}"
                    )
                if feat.numel() == 0:
                    out[ntype] = torch.empty(
                        (0, self.hidden_dim), dtype=torch.float32, device=feat.device
                    )
                else:
                    out[ntype] = self.host_proj(feat)
            else:
                raise ValueError(
                    f"Unsupported node type '{ntype}'. Allowed types: [{NODE_USER}, {NODE_HOST}]"
                )

        return out

    def encode_edge_attributes(
        self,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Encode sliced dynamic edge attributes into hidden edge representation space.

        Args:
            edge_attr: Sliced dynamic edge attribute tensor of shape (E, edge_attr_dim).

        Returns:
            Encoded edge representation tensor of shape (E, edge_embed_dim).
        """
        if not isinstance(edge_attr, torch.Tensor):
            raise TypeError(
                f"edge_attr must be a torch.Tensor, got {type(edge_attr).__name__}"
            )
        _validate_finite_tensor(edge_attr, "edge attributes")

        if edge_attr.numel() == 0:
            return torch.empty(
                (0, self.edge_embed_dim),
                dtype=torch.float32,
                device=edge_attr.device,
            )

        if edge_attr.size(-1) != self.edge_attr_dim:
            raise ValueError(
                f"Expected edge attribute dim {self.edge_attr_dim}, got {edge_attr.size(-1)}"
            )

        return self.edge_encoder(edge_attr)

    def extract_event_embeddings(
        self,
        h_dict: dict[str, torch.Tensor],
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract event-conditioned tripartite entity representations under Decision A10.

        Args:
            h_dict: Computed node representations dictionary containing 'user' and 'host'.
            subgraph: CausalNeighborSubgraph providing batch size and seed node mappings.
            user_indices: Optional explicit local indices into h_dict['user'].
            src_host_indices: Optional explicit local indices into h_dict['host'].
            dst_host_indices: Optional explicit local indices into h_dict['host'].

        Returns:
            Tuple of (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim).
        """
        batch_size = subgraph.batch_size
        device = h_dict.get(
            NODE_USER,
            h_dict.get(NODE_HOST, torch.empty(0)),
        ).device

        if batch_size == 0:
            empty = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
            return empty, empty, empty

        user_emb = h_dict.get(NODE_USER)
        host_emb = h_dict.get(NODE_HOST)

        if user_emb is None or host_emb is None:
            raise ValueError("h_dict must contain both 'user' and 'host' embedding tensors")

        # 1. Explicit index paths
        if (
            user_indices is not None
            and src_host_indices is not None
            and dst_host_indices is not None
        ):
            if not (
                len(user_indices) == len(src_host_indices) == len(dst_host_indices)
            ):
                raise ValueError(
                    f"Index length mismatch: user={len(user_indices)}, "
                    f"src_host={len(src_host_indices)}, dst_host={len(dst_host_indices)}"
                )
            return (
                user_emb[user_indices.to(torch.long)],
                host_emb[src_host_indices.to(torch.long)],
                host_emb[dst_host_indices.to(torch.long)],
            )

        # 2. Automated resolution via subgraph.seed_node_dict
        seeds = subgraph.seed_node_dict
        if "user" in seeds and "src_host" in seeds and "dst_host" in seeds:
            return (
                user_emb[seeds["user"]],
                host_emb[seeds["src_host"]],
                host_emb[seeds["dst_host"]],
            )

        if "user" in seeds and "host" in seeds:
            u_seeds = seeds["user"]
            h_seeds = seeds["host"]
            if len(h_seeds) == 2 * len(u_seeds) and len(u_seeds) == batch_size:
                return (
                    user_emb[u_seeds],
                    host_emb[h_seeds[:batch_size]],
                    host_emb[h_seeds[batch_size:]],
                )
            if len(h_seeds) == len(u_seeds) and len(u_seeds) == batch_size:
                return (
                    user_emb[u_seeds],
                    host_emb[h_seeds],
                    host_emb[h_seeds],
                )

        raise ValueError(
            "Cannot extract event embeddings from subgraph.seed_node_dict. "
            "Please pass explicit user_indices, src_host_indices, dst_host_indices."
        )

    @abstractmethod
    def forward(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute final tripartite entity representations for batch events.

        Args:
            subgraph: Sampled causal neighborhood subgraph.
            user_indices: Optional local indices of event user entities.
            src_host_indices: Optional local indices of event source host entities.
            dst_host_indices: Optional local indices of event destination host entities.

        Returns:
            Tuple of (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim).
            For empty batch (B == 0), returns empty tensors of shape (0, hidden_dim).
        """


class TripartiteEventScoringHead(nn.Module):
    """Decision A10 event-conditioned scoring head: S(e) = f(h_user, h_src_host, h_dst_host).

    Strict Architectural Separation (Decision A10):
    Consumes strictly the three learned entity embedding tensors.
    Edge attributes, auxiliary event attributes, labels, or relation identifiers
    must NOT be passed into or consumed by this head.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.hidden_dim = hidden_dim
        self.in_dim = 3 * hidden_dim
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.act = nn.LeakyReLU(negative_slope=negative_slope)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        h_user: torch.Tensor,
        h_src_host: torch.Tensor,
        h_dst_host: torch.Tensor,
        *extra_args: Any,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        """Compute link compatibility score S(e) for batch authentication events.

        Args:
            h_user: User embedding tensor of shape (B, hidden_dim).
            h_src_host: Source host embedding tensor of shape (B, hidden_dim).
            h_dst_host: Destination host embedding tensor of shape (B, hidden_dim).
            *extra_args: Disallowed extra positional arguments.
            **extra_kwargs: Disallowed extra keyword arguments.

        Returns:
            Compatibility score tensor S(e) of shape (B, 1).
            Higher score indicates stronger compatibility with observed authentication patterns.
        """
        # Strict Decision A10 enforcement: Reject extra arguments
        if extra_args or extra_kwargs:
            extra_names = (
                list(extra_kwargs.keys())
                if extra_kwargs
                else [f"arg_{i}" for i in range(len(extra_args))]
            )
            raise TypeError(
                f"Decision A10 Violation: TripartiteEventScoringHead accepts strictly 3 arguments "
                f"(h_user, h_src_host, h_dst_host). Unexpected inputs provided: {extra_names}. "
                "Historical edge attributes and auxiliary attributes must NOT be injected into "
                "the scoring head."
            )

        # Validate input types
        for name, tensor in [
            ("h_user", h_user),
            ("h_src_host", h_src_host),
            ("h_dst_host", h_dst_host),
        ]:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            _validate_finite_tensor(tensor, name)

        # Validate input dimensions
        if h_user.ndim != 2 or h_src_host.ndim != 2 or h_dst_host.ndim != 2:
            raise ValueError(
                f"All input embeddings must be 2D tensors of shape (B, {self.hidden_dim}). "
                f"Got ndims: h_user={h_user.ndim}, h_src_host={h_src_host.ndim}, "
                f"h_dst_host={h_dst_host.ndim}"
            )

        b_u, d_u = h_user.shape
        b_s, d_s = h_src_host.shape
        b_d, d_d = h_dst_host.shape

        if not (b_u == b_s == b_d):
            raise ValueError(
                f"Batch size mismatch across entity embeddings: "
                f"h_user={b_u}, h_src_host={b_s}, h_dst_host={b_d}"
            )

        if not (d_u == d_s == d_d == self.hidden_dim):
            raise ValueError(
                f"Hidden dimension mismatch: expected {self.hidden_dim}, "
                f"got h_user={d_u}, h_src_host={d_s}, h_dst_host={d_d}"
            )

        # Empty batch handling
        if b_u == 0:
            return torch.empty((0, 1), dtype=torch.float32, device=h_user.device)

        # Decision A10 tripartite concatenation: [h_user || h_src_host || h_dst_host]
        z = torch.cat([h_user, h_src_host, h_dst_host], dim=-1)  # (B, 3 * hidden_dim)
        z1 = self.act(self.fc1(z))  # (B, hidden_dim)
        scores = self.fc2(self.drop(z1))  # (B, 1)

        return scores


class HeteroGNNEventScorer(nn.Module):
    """End-to-end event scoring model coupling heterogeneous encoder with Decision A10 scoring head.

    Enables modular plug-and-play comparability between HeteroGraphSAGE and HeteroGAT.
    """

    def __init__(
        self,
        encoder: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, BaseHeteroGNN):
            raise TypeError(
                f"encoder must be an instance of BaseHeteroGNN, got {type(encoder).__name__}"
            )
        self.encoder = encoder

        if scoring_head is None:
            self.scoring_head = TripartiteEventScoringHead(hidden_dim=encoder.hidden_dim)
        else:
            if not isinstance(scoring_head, TripartiteEventScoringHead):
                raise TypeError(
                    f"scoring_head must be an instance of TripartiteEventScoringHead, "
                    f"got {type(scoring_head).__name__}"
                )
            if scoring_head.hidden_dim != encoder.hidden_dim:
                raise ValueError(
                    f"Dimension mismatch: encoder hidden_dim ({encoder.hidden_dim}) "
                    f"!= scoring_head hidden_dim ({scoring_head.hidden_dim})"
                )
            self.scoring_head = scoring_head

    def forward(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute compatibility score S(e) for batch events."""
        h_u, h_s, h_d = self.encoder(
            subgraph,
            user_indices=user_indices,
            src_host_indices=src_host_indices,
            dst_host_indices=dst_host_indices,
        )
        return self.scoring_head(h_u, h_s, h_d)

    def predict_anomaly_scores(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute operational anomaly score A(e) = -S(e).

        Convention: Higher values indicate higher anomaly priority.
        """
        scores = self.forward(
            subgraph,
            user_indices=user_indices,
            src_host_indices=src_host_indices,
            dst_host_indices=dst_host_indices,
        )
        return -scores
