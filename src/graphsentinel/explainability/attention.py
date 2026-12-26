"""Model-internal GATv2 attention extraction and score-invariance verification.

Design guarantees:
- Calls ``HeteroGAT.get_attention_weights()`` under ``eval()`` and ``torch.no_grad()`` on
  the exact same reconstructed ``CausalNeighborSubgraph``.
- Preserves per-relation, per-destination softmax normalization semantics without summing
  attention coefficients across relations as global importance.
- Verifies score-invariance across attention extraction on the reconstructed subgraph, while
  keeping original ``InferenceAlert`` score-parity status separate (``not_verified`` unless
  exact original chunk/subbatch sampling context is explicitly reproduced and verified).
- Returns an explicit ``not_applicable`` status for ``HeteroGraphSAGE``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from graphsentinel.detection.inference import CheckpointPredictor
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.schema import NODE_HOST, NODE_USER, REVERSE_RELATION_MAP
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.training.collator import map_triples_to_local
from graphsentinel.training.seeds import build_seeds_from_slice_np

ATTENTION_CAVEAT: str = (
    "Attention weights are per-relation, per-destination softmax coefficients from a single "
    "message-passing layer over the sampled neighborhood (fanout=[15, 10]); they cannot be "
    "compared across relations or against residual self_proj and do not prove causality."
)


@dataclass(frozen=True)
class AttentionEdgeAttribution:
    """Single incoming attention edge targeting one of the query's seed entities."""

    target_role: str
    target_entity: str
    relation: str
    source_type: str
    source_entity: str
    mean_alpha: float
    head_alphas: tuple[float, ...]
    edge_count: float | None = None
    edge_last_seen: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "target_role": self.target_role,
            "target_entity": self.target_entity,
            "relation": self.relation,
            "source_type": self.source_type,
            "source_entity": self.source_entity,
            "mean_alpha": round(self.mean_alpha, 6),
            "head_alphas": [round(float(h), 6) for h in self.head_alphas],
        }
        if self.edge_count is not None:
            payload["edge_count"] = int(round(self.edge_count))
        if self.edge_last_seen is not None:
            payload["edge_last_seen"] = float(self.edge_last_seen)
        return payload


@dataclass(frozen=True)
class ModelPredictionVerification:
    """Score-verification breakdown distinguishing invariance from original score parity."""

    model_architecture: str
    model_name: str
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_epoch: int
    original_compatibility_score: float
    original_anomaly_score: float
    recomputed_subgraph_compatibility_score: float | None = None
    recomputed_subgraph_anomaly_score: float | None = None
    recomputed_score_verified: bool = False
    recomputed_score_parity_status: str = "not_verified"
    recomputed_score_parity_reason: str = (
        "No causal subgraph reconstructed or sampling context differs from original batch."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_architecture": self.model_architecture,
            "model_name": self.model_name,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_epoch": self.checkpoint_epoch,
            "compatibility_score": self.original_compatibility_score,
            "anomaly_score": self.original_anomaly_score,
            "score_direction": "higher_is_more_anomalous",
            "recomputed_subgraph_compatibility_score": self.recomputed_subgraph_compatibility_score,
            "recomputed_subgraph_anomaly_score": self.recomputed_subgraph_anomaly_score,
            "recomputed_score_verified": self.recomputed_score_verified,
            "recomputed_score_parity_status": self.recomputed_score_parity_status,
            "recomputed_score_parity_reason": self.recomputed_score_parity_reason,
        }


@dataclass(frozen=True)
class AttentionEvidence:
    """Per-relation, per-destination attention summary for an event explanation."""

    available: bool
    status: str
    model_architecture: str
    attribution_signal: str | None = None
    is_causal_proof: bool = False
    layer_idx: int | None = None
    sampled_fanout: list[int] | None = None
    score_invariance_verified: bool | None = None
    caveat: str | None = None
    per_target_relation_edges: dict[str, dict[str, list[AttentionEdgeAttribution]]] = field(
        default_factory=dict
    )
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "available": self.available,
            "status": self.status,
            "model_architecture": self.model_architecture,
            "is_causal_proof": self.is_causal_proof,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if not self.available:
            return payload

        grouped = {
            role: {
                rel_name: [item.to_dict() for item in items]
                for rel_name, items in rel_map.items()
            }
            for role, rel_map in self.per_target_relation_edges.items()
        }
        payload.update(
            {
                "attribution_signal": self.attribution_signal,
                "layer_idx": self.layer_idx,
                "sampled_fanout": self.sampled_fanout,
                "score_invariance_verified": self.score_invariance_verified,
                "caveat": self.caveat,
                "per_target_relation_edges": grouped,
            }
        )
        return payload


class GATAttentionExtractor:
    """Extract score-invariant GATv2 per-relation attention evidence from pre-alert graphs."""

    @staticmethod
    def _entity_name(tracker: TemporalGraphTracker, ntype: str, gid: int) -> str:
        if ntype == NODE_USER:
            return tracker.indexer.users.get_name(gid)
        return tracker.indexer.hosts.get_name(gid)

    @classmethod
    def extract(
        cls,
        predictor: CheckpointPredictor | None,
        tracker: TemporalGraphTracker | None,
        alert: dict[str, Any],
        *,
        layer_idx: int = 1,
        max_edges_per_relation: int = 10,
        seed: int | None = None,
        exact_sampling_context: bool = False,
        subgraph_pre_alert_available: bool = True,
    ) -> tuple[AttentionEvidence, ModelPredictionVerification]:
        """Compute model score-invariance check and GATv2 attention attribution.

        Note: ``exact_sampling_context`` is retained as a deprecated no-op argument; original
        Phase 7.1 inference parity cannot be verified from reconstructed explanations.
        """
        orig_compat = float(alert["compatibility_score"])
        orig_anom = float(alert["anomaly_score"])
        arch_hint = str(alert.get("model_architecture", "unknown"))

        if predictor is None:
            return (
                AttentionEvidence(
                    available=False,
                    status="unavailable_no_checkpoint",
                    model_architecture=arch_hint,
                    reason="No model checkpoint provided for explanation.",
                ),
                ModelPredictionVerification(
                    model_architecture=arch_hint,
                    model_name=str(alert.get("model_name", "")),
                    checkpoint_path=str(alert.get("checkpoint_path", "")),
                    checkpoint_sha256=str(alert.get("checkpoint_sha256", "")),
                    checkpoint_epoch=int(alert.get("checkpoint_epoch", 0)),
                    original_compatibility_score=orig_compat,
                    original_anomaly_score=orig_anom,
                    recomputed_score_verified=False,
                    recomputed_score_parity_status="not_verified",
                    recomputed_score_parity_reason="No checkpoint supplied.",
                ),
            )

        pred_arch = predictor.model_architecture
        if tracker is None or not subgraph_pre_alert_available:
            return (
                AttentionEvidence(
                    available=False,
                    status="unavailable_no_causal_graph_state",
                    model_architecture=pred_arch,
                    reason="Pre-alert causal graph state G_<t is required to sample subgraph.",
                ),
                ModelPredictionVerification(
                    model_architecture=pred_arch,
                    model_name=predictor.model_name,
                    checkpoint_path=str(predictor.checkpoint_path),
                    checkpoint_sha256=predictor.checkpoint_sha256,
                    checkpoint_epoch=int(predictor.checkpoint.epoch),
                    original_compatibility_score=orig_compat,
                    original_anomaly_score=orig_anom,
                    recomputed_score_verified=False,
                    recomputed_score_parity_status="not_verified",
                    recomputed_score_parity_reason=(
                        "Pre-alert graph state G_<t unavailable for subgraph sampling."
                    ),
                ),
            )

        t_alert = float(int(alert["time"]))
        if tracker.compact_mode and tracker.last_committed_time >= t_alert:
            raise ValueError(
                f"Causal violation: tracker.last_committed_time={tracker.last_committed_time} "
                f">= t_alert={t_alert}."
            )

        user_name = str(alert["src_user"])
        src_name = str(alert["src_computer"])
        dst_name = str(alert["dst_computer"])

        # Do not mutate tracker.indexer during lookup.
        u_gid = tracker.indexer.lookup_user(user_name)
        s_gid = tracker.indexer.lookup_host(src_name)
        d_gid = tracker.indexer.lookup_host(dst_name)

        if u_gid is None or s_gid is None or d_gid is None:
            # Cold-start unseen entities have zero historical edges before t_alert.
            reason = "Target triple contains uninterned pre-alert entity; no incident edges exist."
            return (
                AttentionEvidence(
                    available=False,
                    status=(
                        "not_applicable_graphsage"
                        if not isinstance(predictor.model, HeteroGAT)
                        else "empty_cold_start_neighborhood"
                    ),
                    model_architecture=pred_arch,
                    reason=reason,
                ),
                ModelPredictionVerification(
                    model_architecture=pred_arch,
                    model_name=predictor.model_name,
                    checkpoint_path=str(predictor.checkpoint_path),
                    checkpoint_sha256=predictor.checkpoint_sha256,
                    checkpoint_epoch=int(predictor.checkpoint.epoch),
                    original_compatibility_score=orig_compat,
                    original_anomaly_score=orig_anom,
                    recomputed_score_verified=False,
                    recomputed_score_parity_status="not_verified",
                    recomputed_score_parity_reason=reason,
                ),
            )

        from graphsentinel.graph.sampler import sample_subbatches_with_midpoint_split

        eff_seed = int(seed) if seed is not None else int(predictor.config.seed)
        sampler = HeteroNeighborSampler(
            fanout=list(predictor.config.fanout),
            max_nodes=None,
            max_edges=None,
            seed=eff_seed,
        )
        triples_np = np.array([[u_gid, s_gid, d_gid]], dtype=np.int64)
        seeds = build_seeds_from_slice_np(range(1), triples_np)
        _, subgraph = next(
            iter(
                sample_subbatches_with_midpoint_split(
                    items=range(1),
                    sampler=sampler,
                    build_seeds_fn=lambda _: seeds,
                    query_time=t_alert,
                    full_graph=None,
                    tracker=tracker,
                    e_subbatch_target=None,
                    chunk_index=0,
                )
            )
        )

        # Phase 7.1 InferenceAlert is frozen and omits original batch/subbatch/RNG/subgraph
        # provenance; reconstructed explanations must always report original parity as not_verified.
        parity_verified = False
        parity_status = "not_verified"
        flag_note = (
            " Deprecated exact_sampling_context flag is ignored as parity proof."
            if exact_sampling_context
            else ""
        )
        parity_reason = (
            "Original Phase 7.1 InferenceAlert omits batch/subbatch/RNG/subgraph sampling "
            "context; reconstructed subgraph score parity cannot be independently verified."
            + flag_note
        )

        sg_data = subgraph.subgraph_data
        local_triples = map_triples_to_local(
            sg_data[NODE_USER].node_id,
            sg_data[NODE_HOST].node_id,
            torch.from_numpy(triples_np),
            role_prefix="Explain candidate",
        )
        u_loc = int(local_triples[0, 0].item())
        s_loc = int(local_triples[0, 1].item())
        d_loc = int(local_triples[0, 2].item())
        u_t = local_triples[:, 0].contiguous()
        s_t = local_triples[:, 1].contiguous()
        d_t = local_triples[:, 2].contiguous()

        s_compat_before_t, s_anom_before_t = predictor.score_subgraph(subgraph, u_t, s_t, d_t)
        recomp_compat = float(s_compat_before_t.item())
        recomp_anom = float(s_anom_before_t.item())

        pred_verification = ModelPredictionVerification(
            model_architecture=pred_arch,
            model_name=predictor.model_name,
            checkpoint_path=str(predictor.checkpoint_path),
            checkpoint_sha256=predictor.checkpoint_sha256,
            checkpoint_epoch=int(predictor.checkpoint.epoch),
            original_compatibility_score=orig_compat,
            original_anomaly_score=orig_anom,
            recomputed_subgraph_compatibility_score=round(recomp_compat, 6),
            recomputed_subgraph_anomaly_score=round(recomp_anom, 6),
            recomputed_score_verified=parity_verified,
            recomputed_score_parity_status=parity_status,
            recomputed_score_parity_reason=parity_reason,
        )

        if not isinstance(predictor.model, HeteroGAT):
            return (
                AttentionEvidence(
                    available=False,
                    status="not_applicable_graphsage",
                    model_architecture=pred_arch,
                    reason=(
                        "HeteroGraphSAGE uses relation-specific message passing without "
                        "attention weights."
                    ),
                ),
                pred_verification,
            )

        gat_model: HeteroGAT = predictor.model
        effective_layer = min(int(layer_idx), len(gat_model.layers) - 1)
        gat_model.eval()
        with torch.no_grad():
            att_dict = gat_model.get_attention_weights(
                cls._move_subgraph_for_gat(subgraph, predictor.device),
                layer_idx=effective_layer,
            )
        s_compat_after_t, _ = predictor.score_subgraph(subgraph, u_t, s_t, d_t)
        invariance_ok = math.isclose(
            recomp_compat, float(s_compat_after_t.item()), rel_tol=0.0, abs_tol=1e-7
        )

        user_gids = sg_data[NODE_USER].node_id.detach().cpu().tolist()
        host_gids = sg_data[NODE_HOST].node_id.detach().cpu().tolist()

        target_roles: list[tuple[str, str, int, str]] = [
            ("user", NODE_USER, u_loc, user_name),
            ("src_host", NODE_HOST, s_loc, src_name),
            ("dst_host", NODE_HOST, d_loc, dst_name),
        ]

        grouped: dict[str, dict[str, list[AttentionEdgeAttribution]]] = {}
        for role_name, target_ntype, target_loc, target_ent in target_roles:
            rel_bucket: dict[str, list[AttentionEdgeAttribution]] = {}
            for rel, (att_idx, alpha) in att_dict.items():
                src_type, rel_name, dst_type = rel
                if dst_type != target_ntype:
                    continue
                edge_idx_np = att_idx.detach().cpu().numpy()
                alpha_np = alpha.detach().cpu().numpy()
                mask = edge_idx_np[1] == target_loc
                if not bool(np.any(mask)):
                    continue

                raw_edge_attrs = None
                if rel in sg_data.edge_types and hasattr(sg_data[rel], "edge_attr"):
                    sg_edges_np = sg_data[rel].edge_index.detach().cpu().numpy()
                    if sg_edges_np.shape[1] == edge_idx_np.shape[1] and bool(
                        np.array_equal(sg_edges_np, edge_idx_np)
                    ):
                        raw_edge_attrs = sg_data[rel].edge_attr.detach().cpu().numpy()

                items: list[AttentionEdgeAttribution] = []
                for pos in np.flatnonzero(mask).tolist():
                    s_loc = int(edge_idx_np[0, pos])
                    s_gid_i = int(user_gids[s_loc] if src_type == NODE_USER else host_gids[s_loc])
                    s_ent = cls._entity_name(tracker, src_type, s_gid_i)
                    heads = tuple(float(h) for h in alpha_np[pos].tolist())
                    mean_a = float(np.mean(alpha_np[pos]))
                    ec = float(raw_edge_attrs[pos, 0]) if raw_edge_attrs is not None else None
                    el = float(raw_edge_attrs[pos, 2]) if raw_edge_attrs is not None else None
                    # Report directional role clearly alongside traversed reverse rel if reverse.
                    _ = REVERSE_RELATION_MAP.get(rel, rel)
                    items.append(
                        AttentionEdgeAttribution(
                            target_role=role_name,
                            target_entity=target_ent,
                            relation=rel_name,
                            source_type=src_type,
                            source_entity=s_ent,
                            mean_alpha=mean_a,
                            head_alphas=heads,
                            edge_count=ec,
                            edge_last_seen=el,
                        )
                    )
                items.sort(
                    key=lambda x: (-x.mean_alpha, x.relation, x.source_entity)
                )
                rel_bucket[rel_name] = items[:max_edges_per_relation]
            if rel_bucket:
                grouped[role_name] = rel_bucket

        return (
            AttentionEvidence(
                available=True,
                status="extracted",
                model_architecture=pred_arch,
                attribution_signal="per_relation_per_destination_softmax_attention",
                is_causal_proof=False,
                layer_idx=effective_layer,
                sampled_fanout=list(predictor.config.fanout),
                score_invariance_verified=invariance_ok,
                caveat=ATTENTION_CAVEAT,
                per_target_relation_edges=grouped,
            ),
            pred_verification,
        )

    @staticmethod
    def _move_subgraph_for_gat(subgraph: Any, device: torch.device) -> Any:
        from graphsentinel.detection.inference import _move_subgraph_to_device

        return _move_subgraph_to_device(subgraph, device)
