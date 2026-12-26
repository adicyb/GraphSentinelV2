"""Temporal batch collator and aligned training batch representation.

Implements Phase 4.3 collator under Architectural Decision A10 and Methodological Decision D4:
- Aligns observed anchor events and sampled-unobserved negatives into validated batches.
- Remaps global entity IDs to local node indices in CausalNeighborSubgraph.
- Supports multiple negatives per anchor (K >= 1).
- Rejects inconsistent dimensions, invalid IDs, mismatched timestamps, or missing provenance.
- Works natively with both HeteroGraphSAGE and HeteroGAT without architecture-specific branching.
- Preserves Decision A10: event score is computed only from (h_user, h_src_host, h_dst_host).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from graphsentinel.graph.negative_sampler import NegativeBatch
from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.graph.schema import NODE_HOST, NODE_USER
from graphsentinel.models.gnn_base import BaseHeteroGNN
from graphsentinel.training.anchors import TrainingAnchor


@dataclass(frozen=True)
class TemporalTrainingBatch:
    """Validated, tensor-aligned training batch for contrastive GNN training.

    Attributes:
        anchor_events: Tuple of observed TrainingAnchor instances.
        query_time: Evaluation / scoring timestamp t.
        batch_size: Number of accepted positive anchors (B).
        num_negatives: Number of negative candidates per anchor (K).
        pos_triples: Local node indices in subgraph for positive anchors.
                     Shape (B, 3), columns (local_user_idx, local_src_host_idx, local_dst_host_idx).
        neg_triples: Local node indices in subgraph for sampled-unobserved negatives.
                     Shape (B, 3) if K == 1, or (B, K, 3) if K > 1.
        pos_global_triples: Global tracker entity IDs for positive anchors. Shape (B, 3).
        neg_global_triples: Global tracker entity IDs for negative candidates.
                            Shape (B, 3) if K == 1, or (B, K, 3) if K > 1.
        subgraph: CausalNeighborSubgraph containing the sampled k-hop message-passing neighborhood.
        corruption_modes: Tuple of corruption modes applied to each accepted anchor.
        metadata: Associated telemetry and provenance tokens.
    """

    anchor_events: tuple[TrainingAnchor, ...]
    query_time: float
    batch_size: int
    num_negatives: int
    pos_triples: torch.Tensor
    neg_triples: torch.Tensor
    pos_global_triples: torch.Tensor
    neg_global_triples: torch.Tensor
    subgraph: CausalNeighborSubgraph
    corruption_modes: tuple[str, ...]
    metadata: dict[str, Any]

    def to(self, device: torch.device | str) -> TemporalTrainingBatch:
        """Transfer batch tensors and subgraph data to target device."""
        target_dev = torch.device(device) if isinstance(device, str) else device

        # Subgraph transfer
        gpu_data = self.subgraph.subgraph_data.to(target_dev)
        gpu_seeds = {k: v.to(target_dev) for k, v in self.subgraph.seed_node_dict.items()}
        transferred_subgraph = CausalNeighborSubgraph(
            subgraph_data=gpu_data,
            seed_node_dict=gpu_seeds,
            batch_size=self.subgraph.batch_size,
            query_time=self.subgraph.query_time,
            tracker_instance_id=self.subgraph.tracker_instance_id,
            committed_generation=self.subgraph.committed_generation,
            fanout=self.subgraph.fanout,
            seed=self.subgraph.seed,
        )

        return TemporalTrainingBatch(
            anchor_events=self.anchor_events,
            query_time=self.query_time,
            batch_size=self.batch_size,
            num_negatives=self.num_negatives,
            pos_triples=self.pos_triples.to(target_dev),
            neg_triples=self.neg_triples.to(target_dev),
            pos_global_triples=self.pos_global_triples.to(target_dev),
            neg_global_triples=self.neg_global_triples.to(target_dev),
            subgraph=transferred_subgraph,
            corruption_modes=self.corruption_modes,
            metadata=dict(self.metadata),
        )


def map_global_ids_to_local(
    subgraph_node_ids: torch.Tensor,
    query_ids: torch.Tensor,
    entity_role: str = "Entity",
) -> torch.Tensor:
    """Vectorized global-to-local node ID mapping using `torch.searchsorted`.

    Validates strict bounds (`idx < len(subgraph_node_ids)`) and exact equality
    after `searchsorted` so missing global IDs raise `ValueError` rather than
    silently mapping to neighboring sorted IDs. Handles sorted and unsorted
    1D `subgraph_node_ids`, duplicate/unsorted `query_ids`, large IDs, and
    empty inputs while preserving shape, `torch.long` dtype, and `query_ids.device`.
    """
    if query_ids.numel() == 0:
        return torch.empty(query_ids.shape, dtype=torch.long, device=query_ids.device)

    n_nodes = int(subgraph_node_ids.numel())
    if n_nodes == 0:
        bad_gid = int(query_ids.reshape(-1)[0])
        raise ValueError(
            f"{entity_role} ID {bad_gid} not present in empty sampled subgraph node_ids."
        )

    sub_ids_long = (
        subgraph_node_ids
        if subgraph_node_ids.dtype == torch.long
        else subgraph_node_ids.to(dtype=torch.long)
    )
    if n_nodes <= 1 or bool(torch.all(sub_ids_long[1:] > sub_ids_long[:-1])):
        sorted_ids = sub_ids_long
        orig_indices: torch.Tensor | None = None
    else:
        sorted_ids, orig_indices = torch.sort(sub_ids_long, stable=True)

    flat_queries = query_ids.reshape(-1)
    if flat_queries.dtype != torch.long:
        flat_queries = flat_queries.to(dtype=torch.long)
    search_queries = (
        flat_queries
        if flat_queries.device == sorted_ids.device
        else flat_queries.to(sorted_ids.device)
    ).contiguous()

    idx = torch.searchsorted(sorted_ids, search_queries)
    clamped_idx = idx.clamp(max=n_nodes - 1)
    valid = (idx < n_nodes) & (sorted_ids[clamped_idx] == search_queries)
    if not bool(torch.all(valid)):
        bad_pos = int(torch.nonzero(~valid, as_tuple=False)[0, 0])
        bad_gid = int(search_queries[bad_pos])
        raise ValueError(f"{entity_role} ID {bad_gid} not present in sampled subgraph node_ids.")

    local_flat = orig_indices[idx] if orig_indices is not None else idx
    if local_flat.device != query_ids.device:
        local_flat = local_flat.to(query_ids.device)
    return local_flat.reshape(query_ids.shape)


def map_triples_to_local(
    user_node_ids: torch.Tensor,
    host_node_ids: torch.Tensor,
    global_triples: torch.Tensor,
    role_prefix: str = "Entity",
) -> torch.Tensor:
    """Vectorized remapping for `(..., 3)` `(user, src_host, dst_host)` global ID tensors."""
    if global_triples.ndim < 1 or global_triples.size(-1) != 3:
        raise ValueError(
            f"Expected global_triples trailing dimension 3, "
            f"got shape {tuple(global_triples.shape)}."
        )
    u_local = map_global_ids_to_local(
        user_node_ids,
        global_triples[..., 0],
        entity_role=f"{role_prefix} user",
    )
    h_local = map_global_ids_to_local(
        host_node_ids,
        global_triples[..., 1:3],
        entity_role=f"{role_prefix} host",
    )
    return torch.cat((u_local.unsqueeze(-1), h_local), dim=-1)


class TemporalBatchCollator:
    """Collates positive training anchors and sampled negative candidates into aligned batches."""

    def collate(
        self,
        anchors: Sequence[TrainingAnchor],
        neg_batch: NegativeBatch,
        subgraph: CausalNeighborSubgraph,
        metadata: dict[str, Any] | None = None,
    ) -> TemporalTrainingBatch:
        """Collate anchors, negative batch, and causal subgraph into TemporalTrainingBatch.

        Args:
            anchors: Accepted positive TrainingAnchor instances matching neg_batch.
            neg_batch: NegativeBatch produced by NegativeSampler.
            subgraph: CausalNeighborSubgraph sampled for this batch of seed nodes.
            metadata: Optional additional metadata dictionary.

        Returns:
            Validated TemporalTrainingBatch.
        """
        num_negatives = neg_batch.num_negatives
        b_anchors = len(anchors)
        b_pos = neg_batch.pos_triples.size(0)
        b_neg = neg_batch.neg_triples.size(0)

        # 1. Validate batch count alignment
        if b_anchors != b_pos or b_pos != b_neg:
            raise ValueError(
                f"Batch dimension mismatch: len(anchors)={b_anchors}, "
                f"neg_batch.pos_triples={b_pos}, neg_batch.neg_triples={b_neg}."
            )

        # 2. Empty batch handling
        if b_anchors == 0:
            empty_pos = torch.empty((0, 3), dtype=torch.long)
            empty_neg = (
                torch.empty((0, 3), dtype=torch.long)
                if num_negatives == 1
                else torch.empty((0, num_negatives, 3), dtype=torch.long)
            )
            return TemporalTrainingBatch(
                anchor_events=(),
                query_time=subgraph.query_time,
                batch_size=0,
                num_negatives=num_negatives,
                pos_triples=empty_pos,
                neg_triples=empty_neg,
                pos_global_triples=empty_pos,
                neg_global_triples=empty_neg,
                subgraph=subgraph,
                corruption_modes=(),
                metadata=metadata or {},
            )

        # 3. Validate query timestamp alignment
        query_time = subgraph.query_time
        for idx, anchor in enumerate(anchors):
            if anchor.query_time != query_time:
                raise ValueError(
                    f"Timestamp mismatch at anchor {idx}: anchor.query_time "
                    f"({anchor.query_time}) != subgraph.query_time ({query_time})."
                )

        # 4. Extract global-to-local node index mappings from subgraph
        subgraph_data = subgraph.subgraph_data
        if NODE_USER not in subgraph_data.node_types or NODE_HOST not in subgraph_data.node_types:
            raise ValueError("subgraph.subgraph_data missing required 'user' or 'host' node types.")

        user_node_ids = subgraph_data[NODE_USER].node_id
        host_node_ids = subgraph_data[NODE_HOST].node_id

        # 5. Map positive triples to local subgraph indices (vectorized searchsorted)
        pos_global = neg_batch.pos_triples
        pos_triples_local = map_triples_to_local(
            user_node_ids,
            host_node_ids,
            pos_global,
            role_prefix="Positive",
        )

        # 6. Map negative triples to local subgraph indices (vectorized searchsorted)
        neg_global = neg_batch.neg_triples
        neg_triples_local = map_triples_to_local(
            user_node_ids,
            host_node_ids,
            neg_global,
            role_prefix="Negative candidate",
        )

        batch_metadata = dict(metadata) if metadata else {}
        batch_metadata.update(
            {
                "strategy": neg_batch.strategy.value,
                "tracker_instance_id": subgraph.tracker_instance_id,
                "committed_generation": subgraph.committed_generation,
            }
        )

        return TemporalTrainingBatch(
            anchor_events=tuple(anchors),
            query_time=query_time,
            batch_size=b_anchors,
            num_negatives=num_negatives,
            pos_triples=pos_triples_local,
            neg_triples=neg_triples_local,
            pos_global_triples=pos_global.clone(),
            neg_global_triples=neg_global.clone(),
            subgraph=subgraph,
            corruption_modes=tuple(neg_batch.corruption_modes),
            metadata=batch_metadata,
        )


def extract_batch_node_embeddings(
    model: BaseHeteroGNN,
    batch: TemporalTrainingBatch,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Extract tripartite entity representations for positive anchors and negative candidates.

    Consumes TemporalTrainingBatch and returns tripartite embeddings satisfying Decision A10:
        S(e) = f(h_user, h_src_host, h_dst_host).

    Args:
        model: BaseHeteroGNN instance (HeteroGraphSAGE or HeteroGAT).
        batch: Aligned TemporalTrainingBatch.

    Returns:
        Tuple of (pos_embeddings, neg_embeddings):
            pos_embeddings: (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim).
            neg_embeddings: (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim) if K=1,
                            or (B, K, hidden_dim) if K > 1.
    """
    if batch.batch_size == 0:
        device = model.user_proj[0].weight.device
        dim = model.hidden_dim
        empty_pos = torch.empty((0, dim), dtype=torch.float32, device=device)
        empty_neg = (
            torch.empty((0, dim), dtype=torch.float32, device=device)
            if batch.num_negatives == 1
            else torch.empty((0, batch.num_negatives, dim), dtype=torch.float32, device=device)
        )
        return (empty_pos, empty_pos, empty_pos), (empty_neg, empty_neg, empty_neg)

    # Inductive message-passing representation encoding
    h_dict = model.encode_nodes(batch.subgraph)
    user_emb = h_dict[NODE_USER]
    host_emb = h_dict[NODE_HOST]

    # Positive tripartite embeddings: (B, hidden_dim)
    pos_u = user_emb[batch.pos_triples[:, 0]]
    pos_s = host_emb[batch.pos_triples[:, 1]]
    pos_d = host_emb[batch.pos_triples[:, 2]]

    # Negative tripartite embeddings
    if batch.num_negatives == 1:
        neg_u = user_emb[batch.neg_triples[:, 0]]
        neg_s = host_emb[batch.neg_triples[:, 1]]
        neg_d = host_emb[batch.neg_triples[:, 2]]
    else:
        # Shapes: (B, K, hidden_dim)
        neg_u = user_emb[batch.neg_triples[:, :, 0]]
        neg_s = host_emb[batch.neg_triples[:, :, 1]]
        neg_d = host_emb[batch.neg_triples[:, :, 2]]

    return (pos_u, pos_s, pos_d), (neg_u, neg_s, neg_d)
