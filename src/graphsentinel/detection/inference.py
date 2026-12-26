"""Additive, label-free GNN inference engine and bounded alert pipeline.

Implements Phase 7.1 cleanly on top of the frozen A10 / D4 research core without
modifying models, graph storage, sampling, standardizer, training, or evaluation code:
- CheckpointPredictor: loads v1.0-v1.4 GNN checkpoints (HeteroGraphSAGE / HeteroGAT),
  verifies embedded vs. external EdgeFeatureStandardizer parity, and executes inference
  under eval() + torch.no_grad().
- InferenceAlert & TopKAlertBuffer: bounded-memory per-day top-K alert ranking under
  canonical SortKey6 deterministic tie-breaking and atomic JSONL export.
- TemporalInferenceEngine: strictly causal, label-free chronological scoring pipeline
  preserving score-before-update atomic timestamp batching and midpoint splitting.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.ingestion.base import ValidationReport
from graphsentinel.ingestion.lanl.auth import iter_auth, parse_line
from graphsentinel.ingestion.lanl.records import AuthRecord
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import BaseHeteroGNN, TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CheckpointManager, GNNCheckpoint
from graphsentinel.training.collator import map_triples_to_local
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.seeds import build_seeds_from_slice_np
from graphsentinel.training.stream import ChronologicalEventIterator
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    resolve_vectorized_slice_entities,
)
from graphsentinel.utils.chronological import (
    TEST_END_TIME,
    TEST_START_TIME,
    TRAIN_END_TIME,
    get_split_partition,
    time_to_day,
)
from graphsentinel.utils.provenance import (
    compute_file_sha256,
    get_peak_ram_mb,
    utc_now_iso,
    write_json_atomic,
)

DEFAULT_ALERT_BUDGETS_PER_DAY: Final[tuple[int, ...]] = (50, 100, 500, 1000)
SCORE_DIRECTION: Final[str] = "higher_is_more_anomalous"
_STD_PREFIX: Final[str] = "edge_standardizer."
_SortKey6 = tuple[float, int, str, str, str, str]


@dataclass(frozen=True, slots=True)
class InferenceAlert:
    """Ranked or candidate alert record produced by Phase 7.1 causal inference."""

    time: int
    day_index: int
    split: SplitPartition
    src_user: str
    dst_user: str
    src_computer: str
    dst_computer: str
    auth_type: str
    logon_type: str
    orientation: str
    result: str
    modality_mask: tuple[int, int, int]
    event_id: str
    model_name: str
    model_architecture: str
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_schema_version: str
    checkpoint_epoch: int
    compatibility_score: float
    anomaly_score: float
    score_direction: str = SCORE_DIRECTION
    stream_seq: int = 0
    line_no: int | None = None
    is_cold_start_user: bool = False
    is_cold_start_src_host: bool = False
    is_cold_start_dst_host: bool = False
    rank: int | None = None
    in_budgets: tuple[int, ...] = ()

    @property
    def primary_key(self) -> tuple[int, str, str, str]:
        """Return canonical Decision D1 / Rule L1 event key."""
        return (self.time, self.src_user, self.src_computer, self.dst_computer)

    @property
    def sort_key(self) -> _SortKey6:
        """Return canonical 6-field deterministic ranking key matching ScoredEvent."""
        return (
            -self.anomaly_score,
            self.time,
            self.src_user,
            self.src_computer,
            self.dst_computer,
            self.event_id,
        )

    def to_scored_event(self) -> ScoredEvent:
        """Convert to canonical ScoredEvent for downstream interoperability."""
        return ScoredEvent(
            time=self.time,
            src_user=self.src_user,
            src_computer=self.src_computer,
            dst_computer=self.dst_computer,
            model_name=self.model_name,
            score=self.anomaly_score,
            score_direction=self.score_direction,
            split=self.split,
            day_index=self.day_index,
            modality_mask=self.modality_mask,
            event_id=self.event_id,
        )

    def with_rank(
        self,
        rank: int,
        budgets_per_day: Sequence[int] = DEFAULT_ALERT_BUDGETS_PER_DAY,
    ) -> InferenceAlert:
        """Return a copy annotated with 1-based daily rank and matching alert budgets."""
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        matched = tuple(sorted(int(k) for k in budgets_per_day if rank <= int(k)))
        return dataclasses.replace(self, rank=int(rank), in_budgets=matched)

    def to_dict(self) -> dict[str, Any]:
        """Serialize alert with full provenance and score consistency checks."""
        return {
            "time": self.time,
            "day_index": self.day_index,
            "split": self.split.name,
            "src_user": self.src_user,
            "dst_user": self.dst_user,
            "src_computer": self.src_computer,
            "dst_computer": self.dst_computer,
            "auth_type": self.auth_type,
            "logon_type": self.logon_type,
            "orientation": self.orientation,
            "result": self.result,
            "modality_mask": list(self.modality_mask),
            "event_id": self.event_id,
            "stream_seq": self.stream_seq,
            "line_no": self.line_no,
            "model_name": self.model_name,
            "model_architecture": self.model_architecture,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_schema_version": self.checkpoint_schema_version,
            "checkpoint_epoch": self.checkpoint_epoch,
            "compatibility_score": self.compatibility_score,
            "anomaly_score": self.anomaly_score,
            "score_direction": self.score_direction,
            "is_cold_start_user": self.is_cold_start_user,
            "is_cold_start_src_host": self.is_cold_start_src_host,
            "is_cold_start_dst_host": self.is_cold_start_dst_host,
            "rank": self.rank,
            "in_budgets": list(self.in_budgets),
        }


@dataclass
class InferenceMetrics:
    """Operational telemetry collected during label-free GNN inference."""

    total_input_events: int = 0
    eligible_logon_events: int = 0
    skipped_non_logon_events: int = 0
    rejected_or_invalid_events: int = 0
    scored_events: int = 0
    cold_start_user_events: int = 0
    cold_start_src_host_events: int = 0
    cold_start_dst_host_events: int = 0
    cold_start_events_total: int = 0
    unique_cold_start_users: int = 0
    unique_cold_start_hosts: int = 0
    midpoint_subbatch_splits: int = 0
    batches_processed: int = 0
    subbatches_processed: int = 0
    timestamps_committed: int = 0
    evicted_low_score_events: int = 0
    retained_alerts: int = 0
    daily_candidate_counts: dict[int, int] = field(default_factory=dict)
    daily_alert_counts: dict[int, int] = field(default_factory=dict)
    duration_seconds: float = 0.0
    throughput_events_per_sec: float = 0.0
    peak_rss_mb: float = 0.0
    peak_gpu_memory_mb: float = 0.0
    model_architecture: str = ""
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""
    checkpoint_schema_version: str = ""
    checkpoint_epoch: int = 0
    standardizer_sha256: str | None = None
    device: str = "cpu"
    max_events_limit: int | None = None
    stopped_by_max_events: bool = False
    rejected_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert operational metrics to JSON-serializable dictionary."""
        return {
            "total_input_events": self.total_input_events,
            "eligible_logon_events": self.eligible_logon_events,
            "skipped_non_logon_events": self.skipped_non_logon_events,
            "rejected_or_invalid_events": self.rejected_or_invalid_events,
            "scored_events": self.scored_events,
            "cold_start_user_events": self.cold_start_user_events,
            "cold_start_src_host_events": self.cold_start_src_host_events,
            "cold_start_dst_host_events": self.cold_start_dst_host_events,
            "cold_start_events_total": self.cold_start_events_total,
            "unique_cold_start_users": self.unique_cold_start_users,
            "unique_cold_start_hosts": self.unique_cold_start_hosts,
            "midpoint_subbatch_splits": self.midpoint_subbatch_splits,
            "batches_processed": self.batches_processed,
            "subbatches_processed": self.subbatches_processed,
            "timestamps_committed": self.timestamps_committed,
            "evicted_low_score_events": self.evicted_low_score_events,
            "retained_alerts": self.retained_alerts,
            "daily_candidate_counts": dict(self.daily_candidate_counts),
            "daily_alert_counts": dict(self.daily_alert_counts),
            "duration_seconds": round(self.duration_seconds, 6),
            "throughput_events_per_sec": round(self.throughput_events_per_sec, 3),
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "peak_gpu_memory_mb": round(self.peak_gpu_memory_mb, 3),
            "model_architecture": self.model_architecture,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_schema_version": self.checkpoint_schema_version,
            "checkpoint_epoch": self.checkpoint_epoch,
            "standardizer_sha256": self.standardizer_sha256,
            "device": self.device,
            "max_events_limit": self.max_events_limit,
            "stopped_by_max_events": self.stopped_by_max_events,
            "rejected_reasons": dict(self.rejected_reasons),
        }


def _move_subgraph_to_device(
    subgraph: CausalNeighborSubgraph,
    device: torch.device,
) -> CausalNeighborSubgraph:
    """Copy CausalNeighborSubgraph tensors onto target device cleanly."""
    if device.type == "cpu":
        return subgraph
    gpu_data = subgraph.subgraph_data.to(device)
    gpu_seeds = {k: v.to(device) for k, v in subgraph.seed_node_dict.items()}
    return CausalNeighborSubgraph(
        subgraph_data=gpu_data,
        seed_node_dict=gpu_seeds,
        batch_size=subgraph.batch_size,
        query_time=subgraph.query_time,
        tracker_instance_id=subgraph.tracker_instance_id,
        committed_generation=subgraph.committed_generation,
        fanout=subgraph.fanout,
        seed=subgraph.seed,
    )


def _training_config_from_checkpoint(raw_cfg: dict[str, Any]) -> TrainingConfig:
    """Reconstruct validated TrainingConfig across checkpoint schemas v1.0-v1.4."""
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint config must be a dict, got {type(raw_cfg).__name__}.")
    valid_fields = {f.name for f in dataclasses.fields(TrainingConfig)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    if "model_type" not in filtered:
        raise ValueError("Checkpoint config missing required field 'model_type'.")
    return TrainingConfig.from_dict(filtered)


def _build_embedded_standardizer(
    model_state_dict: dict[str, Any],
    provenance: dict[str, Any] | None,
    strict_d4_standardizer: bool,
) -> EdgeFeatureStandardizer:
    """Reconstruct EdgeFeatureStandardizer strictly from checkpoint state_dict buffers."""
    train_end_val = float(TRAIN_END_TIME)
    if provenance is not None and "train_end_time" in provenance:
        train_end_val = float(provenance["train_end_time"])
    if strict_d4_standardizer and train_end_val != float(TRAIN_END_TIME):
        raise ValueError(
            f"Embedded checkpoint standardizer train_end_time={train_end_val} != "
            f"frozen D4 {float(TRAIN_END_TIME)}."
        )

    std = EdgeFeatureStandardizer(train_end_time=train_end_val)
    std_subdict: dict[str, torch.Tensor] = {}
    for k, v in model_state_dict.items():
        if k.startswith(_STD_PREFIX):
            sub_key = k[len(_STD_PREFIX) :]
            if not isinstance(v, torch.Tensor):
                raise ValueError(f"Invalid embedded standardizer entry '{k}'.")
            if v.is_floating_point() and not torch.isfinite(v).all():
                raise ValueError(f"Non-finite values in embedded standardizer tensor '{k}'.")
            std_subdict[sub_key] = v

    std.load_state_dict(std_subdict, strict=True)
    for rel in ALL_RELATIONS:
        std_buf = std.get_std_unchecked(rel) if hasattr(std, "get_std_unchecked") else None
        if std_buf is None:
            key = f"{rel[0]}__{rel[1]}__{rel[2]}"
            mean_buf = getattr(std, f"mean_{key}")
            std_val = getattr(std, f"std_{key}")
            if not torch.isfinite(mean_buf).all() or not torch.isfinite(std_val).all():
                raise ValueError(f"Non-finite standardizer buffer for relation {rel}.")
            if (std_val < 0).any():
                raise ValueError(f"Negative std buffer in checkpoint for relation {rel}.")
    std.is_fitted = True
    std.provenance_metadata = dict(provenance) if isinstance(provenance, dict) else {}
    std.eval()
    return std


def _verify_external_matches_embedded(
    external_std: EdgeFeatureStandardizer,
    model_state_dict: dict[str, Any],
) -> None:
    """Reject any numerical mismatch between external standardizer and checkpoint buffers."""
    for rel in ALL_RELATIONS:
        rel_key = f"{rel[0]}__{rel[1]}__{rel[2]}"
        for prefix in ("mean", "std", "count"):
            ckpt_key = f"{_STD_PREFIX}{prefix}_{rel_key}"
            if ckpt_key not in model_state_dict:
                raise ValueError(
                    f"Checkpoint missing expected standardizer buffer '{ckpt_key}'."
                )
            ckpt_t = model_state_dict[ckpt_key].detach().cpu()
            ext_t = getattr(external_std, f"{prefix}_{rel_key}").detach().cpu()
            if ckpt_t.shape != ext_t.shape:
                raise ValueError(
                    f"Standardizer shape mismatch for '{ckpt_key}': "
                    f"checkpoint={tuple(ckpt_t.shape)} vs external={tuple(ext_t.shape)}."
                )
            if ckpt_t.is_floating_point():
                if not torch.allclose(ckpt_t.float(), ext_t.float(), rtol=0.0, atol=1e-6):
                    diff = float((ckpt_t.float() - ext_t.float()).abs().max().item())
                    raise ValueError(
                        f"Standardizer tensor mismatch for '{ckpt_key}': "
                        f"max_abs_diff={diff:.3e}."
                    )
            else:
                if not torch.equal(ckpt_t.long(), ext_t.long()):
                    raise ValueError(
                        f"Standardizer count mismatch for '{ckpt_key}': "
                        f"checkpoint={ckpt_t.item()} vs external={ext_t.item()}."
                    )


class CheckpointPredictor:
    """Label-free frozen GNN predictor loaded from v1.0-v1.4 training checkpoints."""

    def __init__(
        self,
        *,
        checkpoint: GNNCheckpoint,
        checkpoint_path: Path,
        checkpoint_sha256: str,
        config: TrainingConfig,
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
        standardizer: EdgeFeatureStandardizer | None,
        standardizer_path: Path | None,
        standardizer_sha256: str | None,
        device: torch.device,
    ) -> None:
        self.checkpoint = checkpoint
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = checkpoint_sha256
        self.config = config
        self.model = model
        self.scoring_head = scoring_head
        self.standardizer = standardizer
        self.standardizer_path = standardizer_path
        self.standardizer_sha256 = standardizer_sha256
        self.device = device
        self.model_architecture = config.model_type.lower()
        self.model_name = type(model).__name__

        self.model.to(self.device)
        self.scoring_head.to(self.device)
        if self.standardizer is not None:
            self.standardizer.to(self.device)
            self.standardizer.eval()
        self.model.eval()
        self.scoring_head.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        config_path: str | Path | None = None,
        standardizer_path: str | Path | None = None,
        device: str | torch.device | None = None,
        strict_d4_standardizer: bool = True,
        allow_embedded_standardizer: bool = False,
    ) -> CheckpointPredictor:
        """Load and validate a trained GNN checkpoint cleanly for label-free inference."""
        ckpt_path = Path(checkpoint_path)
        ckpt_mgr = CheckpointManager(checkpoint_dir=ckpt_path.parent)
        ckpt = ckpt_mgr.load(ckpt_path, map_location="cpu")

        if config_path is not None:
            cfg = TrainingConfig.from_yaml(config_path)
            ckpt_mgr.verify_compatibility(ckpt, cfg)
        else:
            cfg = _training_config_from_checkpoint(ckpt.config)
            ckpt_mgr.verify_compatibility(ckpt, cfg)

        has_embedded_std = any(k.startswith(_STD_PREFIX) for k in ckpt.model_state_dict)
        resolved_std_path: Path | None = None
        resolved_std_sha: str | None = None
        standardizer: EdgeFeatureStandardizer | None = None

        if has_embedded_std:
            candidate_str = (
                str(standardizer_path)
                if standardizer_path is not None
                else cfg.standardizer_path
            )
            if candidate_str is not None:
                cand_path = Path(candidate_str)
                if not cand_path.exists():
                    if allow_embedded_standardizer and standardizer_path is None:
                        standardizer = _build_embedded_standardizer(
                            ckpt.model_state_dict,
                            ckpt.standardizer_provenance,
                            strict_d4_standardizer=strict_d4_standardizer,
                        )
                    else:
                        raise FileNotFoundError(
                            f"EdgeFeatureStandardizer not found: '{cand_path}'."
                        )
                else:
                    standardizer = EdgeFeatureStandardizer.load(cand_path)
                    if not standardizer.is_fitted:
                        raise ValueError(
                            f"EdgeFeatureStandardizer at '{cand_path}' is not fitted."
                        )
                    if strict_d4_standardizer and float(standardizer.train_end_time) != float(
                        TRAIN_END_TIME
                    ):
                        raise ValueError(
                            f"Standardizer train_end_time={standardizer.train_end_time} != "
                            f"frozen D4 {float(TRAIN_END_TIME)}."
                        )
                    _verify_external_matches_embedded(standardizer, ckpt.model_state_dict)
                    resolved_std_path = cand_path
                    resolved_std_sha = compute_file_sha256(cand_path)
            elif allow_embedded_standardizer:
                standardizer = _build_embedded_standardizer(
                    ckpt.model_state_dict,
                    ckpt.standardizer_provenance,
                    strict_d4_standardizer=strict_d4_standardizer,
                )
            else:
                raise ValueError(
                    "Checkpoint embeds EdgeFeatureStandardizer buffers, but no external "
                    "standardizer_path was provided (or allow_embedded_standardizer=False)."
                )
        else:
            if standardizer_path is not None:
                raise ValueError(
                    f"Standardizer mismatch: '{standardizer_path}' supplied, but checkpoint "
                    f"'{ckpt_path}' was trained without an EdgeFeatureStandardizer."
                )

        model = cls._instantiate_encoder(cfg, standardizer)
        scoring_head = TripartiteEventScoringHead(
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            negative_slope=cfg.negative_slope,
        )
        model.load_state_dict(ckpt.model_state_dict, strict=True)
        scoring_head.load_state_dict(ckpt.scoring_head_state_dict, strict=True)
        cls._validate_finite_parameters(model, scoring_head)

        if device is None:
            dev_str = cfg.device
            target_device = (
                torch.device("cpu")
                if (dev_str == "cuda" and not torch.cuda.is_available())
                else torch.device(dev_str)
            )
        elif isinstance(device, str):
            target_device = (
                torch.device("cpu")
                if (device == "cuda" and not torch.cuda.is_available())
                else torch.device(device)
            )
        else:
            target_device = device

        return cls(
            checkpoint=ckpt,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=compute_file_sha256(ckpt_path),
            config=cfg,
            model=model,
            scoring_head=scoring_head,
            standardizer=standardizer,
            standardizer_path=resolved_std_path,
            standardizer_sha256=resolved_std_sha,
            device=target_device,
        )

    @staticmethod
    def _instantiate_encoder(
        cfg: TrainingConfig,
        standardizer: EdgeFeatureStandardizer | None,
    ) -> BaseHeteroGNN:
        arch = cfg.model_type.lower()
        if arch == "graphsage":
            return HeteroGraphSAGE(
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                user_feat_dim=cfg.user_feat_dim,
                host_feat_dim=cfg.host_feat_dim,
                edge_attr_dim=cfg.edge_attr_dim,
                edge_embed_dim=cfg.edge_embed_dim,
                dropout=cfg.dropout,
                edge_standardizer=standardizer,
            )
        if arch == "gat":
            return HeteroGAT(
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                heads=cfg.heads,
                head_dim=cfg.head_dim,
                user_feat_dim=cfg.user_feat_dim,
                host_feat_dim=cfg.host_feat_dim,
                edge_attr_dim=cfg.edge_attr_dim,
                edge_embed_dim=cfg.edge_embed_dim,
                dropout=cfg.dropout,
                negative_slope=cfg.negative_slope,
                edge_standardizer=standardizer,
            )
        raise ValueError(f"Unsupported model_type '{cfg.model_type}'.")

    @staticmethod
    def _validate_finite_parameters(
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
    ) -> None:
        for mod_name, mod in (("model", model), ("scoring_head", scoring_head)):
            for p_name, tensor in mod.state_dict().items():
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise ValueError(
                        f"Non-finite values detected in {mod_name} state '{p_name}'."
                    )

    @torch.no_grad()
    def score_subgraph(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor,
        src_host_indices: torch.Tensor,
        dst_host_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute finite compatibility S(e) and anomaly A(e) = -S(e) on target device."""
        self.model.eval()
        self.scoring_head.eval()
        sg_dev = _move_subgraph_to_device(subgraph, self.device)
        u_dev = user_indices.to(self.device, dtype=torch.long)
        s_dev = src_host_indices.to(self.device, dtype=torch.long)
        d_dev = dst_host_indices.to(self.device, dtype=torch.long)

        h_u, h_s, h_d = self.model(
            sg_dev,
            user_indices=u_dev,
            src_host_indices=s_dev,
            dst_host_indices=d_dev,
        )
        s_compat = self.scoring_head(h_u, h_s, h_d).squeeze(-1)
        if s_compat.numel() > 0 and not torch.isfinite(s_compat).all():
            raise ValueError("Non-finite compatibility score produced during inference.")
        s_anom = -s_compat
        return s_compat, s_anom


class TopKAlertBuffer:
    """Bounded-memory daily top-K alert ranking buffer with atomic JSONL export."""

    def __init__(
        self,
        budgets_per_day: Sequence[int] = DEFAULT_ALERT_BUDGETS_PER_DAY,
        *,
        prune_threshold: int | None = None,
    ) -> None:
        if not budgets_per_day:
            raise ValueError("budgets_per_day must contain at least one positive budget.")
        parsed = sorted({int(k) for k in budgets_per_day})
        if any(k <= 0 for k in parsed):
            raise ValueError(f"All alert budgets must be positive, got {list(budgets_per_day)}.")

        self.budgets_per_day: tuple[int, ...] = tuple(parsed)
        self.k_max: int = max(self.budgets_per_day)
        default_prune = max(2 * self.k_max, 2048)
        self.prune_threshold: int = (
            default_prune if prune_threshold is None else int(prune_threshold)
        )
        if self.prune_threshold <= self.k_max:
            raise ValueError(
                f"prune_threshold ({self.prune_threshold}) must exceed k_max ({self.k_max})."
            )

        self._day_buffers: dict[int, list[tuple[_SortKey6, int, InferenceAlert]]] = defaultdict(
            list
        )
        self._day_worst_key: dict[int, tuple[_SortKey6, int]] = {}
        self._day_candidate_counts: dict[int, int] = defaultdict(int)
        self._day_evicted_counts: dict[int, int] = defaultdict(int)
        self._total_candidates: int = 0
        self._evicted_count: int = 0
        self._max_buffer_len_observed: int = 0
        self._finalized: bool = False
        self._ranked_by_day: dict[int, list[InferenceAlert]] = {}

    @property
    def total_candidates(self) -> int:
        """Total number of scored candidate alerts ingested."""
        return self._total_candidates

    @property
    def evicted_count(self) -> int:
        """Number of scored candidates pruned/rejected because better top-K alerts existed."""
        return self._evicted_count

    @property
    def daily_candidate_counts(self) -> dict[int, int]:
        """Candidate counts observed per calendar day."""
        return {d: c for d, c in sorted(self._day_candidate_counts.items())}

    @property
    def daily_evicted_counts(self) -> dict[int, int]:
        """Evicted candidate counts per calendar day."""
        return {d: c for d, c in sorted(self._day_evicted_counts.items())}

    @property
    def daily_alert_counts(self) -> dict[int, int]:
        """Number of retained top-K_max alerts per calendar day."""
        if not self._finalized:
            self.finalize()
        return {d: len(alerts) for d, alerts in sorted(self._ranked_by_day.items())}

    @property
    def max_buffer_len_observed(self) -> int:
        """Peak single-day buffer occupancy observed prior to pruning."""
        return self._max_buffer_len_observed

    @property
    def is_finalized(self) -> bool:
        """Whether finalize() has ranked and finalized retained alerts."""
        return self._finalized

    def add(self, alert: InferenceAlert) -> bool:
        """Ingest one scored alert while maintaining bounded per-day top-K_max memory.

        Returns:
            True if the alert entered the bounded buffer (still subject to later eviction
            if better alerts arrive); False if immediately dominated by the current top-K_max.
        """
        if self._finalized:
            raise RuntimeError("Cannot add alerts after finalize() has been called.")
        if alert.score_direction != SCORE_DIRECTION:
            raise ValueError(
                f"Unsupported score_direction '{alert.score_direction}'; "
                f"expected '{SCORE_DIRECTION}'."
            )
        if not (math.isfinite(alert.compatibility_score) and math.isfinite(alert.anomaly_score)):
            raise ValueError("Cannot buffer alert with non-finite score.")
        if not math.isclose(
            alert.anomaly_score,
            -alert.compatibility_score,
            rel_tol=1e-7,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Score sign invariant violated: anomaly_score={alert.anomaly_score} "
                f"!= -compatibility_score={-alert.compatibility_score}."
            )

        seq_idx = self._total_candidates
        self._total_candidates += 1
        day_idx = int(alert.day_index)
        self._day_candidate_counts[day_idx] += 1

        sort_key = alert.sort_key
        comp_key = (sort_key, seq_idx)
        worst = self._day_worst_key.get(day_idx)

        if worst is not None and comp_key >= worst:
            self._evicted_count += 1
            self._day_evicted_counts[day_idx] += 1
            return False

        buf = self._day_buffers[day_idx]
        buf.append((sort_key, seq_idx, alert))
        if len(buf) > self._max_buffer_len_observed:
            self._max_buffer_len_observed = len(buf)

        if len(buf) >= self.prune_threshold:
            buf.sort(key=lambda item: (item[0], item[1]))
            evicted_now = len(buf) - self.k_max
            del buf[self.k_max :]
            self._day_worst_key[day_idx] = (buf[-1][0], buf[-1][1])
            self._evicted_count += evicted_now
            self._day_evicted_counts[day_idx] += evicted_now

        return True

    def finalize(self) -> dict[int, list[InferenceAlert]]:
        """Sort each day's buffer, trim to k_max, assign 1-based daily ranks, and lock buffer."""
        if self._finalized:
            return {d: list(v) for d, v in self._ranked_by_day.items()}

        ranked: dict[int, list[InferenceAlert]] = {}
        for day_idx in sorted(self._day_buffers.keys()):
            buf = self._day_buffers[day_idx]
            buf.sort(key=lambda item: (item[0], item[1]))
            if len(buf) > self.k_max:
                evicted_now = len(buf) - self.k_max
                del buf[self.k_max :]
                self._evicted_count += evicted_now
                self._day_evicted_counts[day_idx] += evicted_now

            day_alerts = [
                item[2].with_rank(rank=rank_pos, budgets_per_day=self.budgets_per_day)
                for rank_pos, item in enumerate(buf, start=1)
            ]
            ranked[day_idx] = day_alerts
            if buf:
                self._day_worst_key[day_idx] = (buf[-1][0], buf[-1][1])

        self._ranked_by_day = ranked
        self._finalized = True
        return {d: list(v) for d, v in self._ranked_by_day.items()}

    def get_alerts(
        self,
        *,
        k: int | None = None,
        day_index: int | None = None,
    ) -> list[InferenceAlert]:
        """Return ranked alerts ordered by day ascending, then daily rank ascending."""
        if k is not None:
            k_int = int(k)
            if k_int <= 0 or k_int > self.k_max:
                raise ValueError(
                    f"Requested top-k={k_int} must be in [1, k_max={self.k_max}]."
                )
        else:
            k_int = self.k_max

        if not self._finalized:
            self.finalize()

        days = (
            [int(day_index)] if day_index is not None else sorted(self._ranked_by_day.keys())
        )
        out: list[InferenceAlert] = []
        for d in days:
            day_list = self._ranked_by_day.get(d, [])
            out.extend(day_list[:k_int])
        return out

    def export_jsonl(
        self,
        output_path: str | Path,
        *,
        k: int | None = None,
        day_index: int | None = None,
    ) -> Path:
        """Atomically serialize ranked alerts to JSONL (unified top-K_max or filtered K)."""
        alerts = self.get_alerts(k=k, day_index=day_index)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for alert in alerts:
                    f.write(json.dumps(alert.to_dict(), separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dst)
            try:
                dir_fd = os.open(str(dst.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return dst


@dataclass(frozen=True)
class InferenceRunResult:
    """Complete result bundle returned by TemporalInferenceEngine.run()."""

    alerts_buffer: TopKAlertBuffer
    metrics: InferenceMetrics
    tracker: TemporalGraphTracker
    jsonl_path: Path | None = None
    metrics_path: Path | None = None


def _validate_no_test_partition_bounds(min_time: int | None, max_time: int | None) -> None:
    """Reject any explicit chronological window intersecting D4 Test [1036800, 1296000)."""
    lo = 0 if min_time is None else int(min_time)
    hi = TEST_END_TIME if max_time is None else int(max_time)
    if lo < 0:
        raise ValueError(f"min_time cannot be negative, got {lo}.")
    if max_time is not None and hi <= lo:
        raise ValueError(f"Empty or inverted window: min_time={lo} >= max_time={hi}.")
    if lo < TEST_END_TIME and hi > TEST_START_TIME:
        raise ValueError(
            f"Test partition [{TEST_START_TIME}, {TEST_END_TIME}) evaluation is prohibited in "
            f"Phase 7.1 (requested window [{lo}, {hi}) overlaps D4 Test)."
        )


def _validate_event_not_in_test(timestamp: float | int) -> None:
    """Enforce strict Test-partition exclusion [1036800, 1296000) on streamed timestamps."""
    t_val = float(timestamp)
    if TEST_START_TIME <= t_val < TEST_END_TIME:
        raise ValueError(
            f"Test partition protection triggered: timestamp t={t_val} falls inside "
            f"protected D4 Test interval [{TEST_START_TIME}, {TEST_END_TIME})."
        )


def _is_finite_real_number(val: Any) -> bool:
    """Return True if val is an int/float/NumPy scalar (not bool) and finite."""
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return math.isfinite(float(val))
    return False


def _validate_restored_state_temporal_integrity(
    data: dict[str, Any],
    *,
    source_desc: str,
) -> None:
    """Verify structural and temporal integrity of restored graph state before D4 inference.

    Important: This performs structural temporal-integrity validation of internal
    TemporalGraphTracker / AsOfEdgeHistory fields and watermarks against
    TEST_START_TIME (1,036,800s). Because serialized state dictionaries do not carry
    external cryptographic signatures, this check verifies internal consistency and
    non-Test bounds rather than serving as a cryptographic proof of provenance.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Invalid graph state ({source_desc}): expected dict payload.")
    if data.get("compact_mode") is not True:
        raise ValueError(
            f"Invalid graph state ({source_desc}): "
            "TemporalInferenceEngine requires compact_mode=True."
        )

    required_keys = (
        "tracker_instance_id",
        "committed_generation",
        "committed_user_count",
        "committed_host_count",
        "last_committed_time",
        "indexer",
        "edge_history",
        "triple_history",
    )
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            f"missing required fields {missing}."
        )

    gen = data["committed_generation"]
    nu = data["committed_user_count"]
    nh = data["committed_host_count"]
    if (
        isinstance(gen, bool)
        or isinstance(nu, bool)
        or isinstance(nh, bool)
        or not isinstance(gen, (int, np.integer))
        or not isinstance(nu, (int, np.integer))
        or not isinstance(nh, (int, np.integer))
        or int(gen) < 0
        or int(nu) < 0
        or int(nh) < 0
    ):
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "invalid negative or non-integer generation/entity counts."
        )
    gen_i, nu_i, nh_i = int(gen), int(nu), int(nh)

    last_committed_raw = data["last_committed_time"]
    if not _is_finite_real_number(last_committed_raw):
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "last_committed_time is missing or non-finite."
        )
    last_committed = float(last_committed_raw)
    if last_committed >= TEST_START_TIME:
        raise ValueError(
            f"Test-period or later history prohibited in Phase 7.1 ({source_desc}): "
            f"last_committed_time={last_committed} >= TEST_START_TIME ({TEST_START_TIME})."
        )

    indexer = data["indexer"]
    if not isinstance(indexer, dict):
        raise ValueError(f"Unverifiable graph state ({source_desc}): invalid indexer payload.")
    users_ns = indexer.get("users")
    hosts_ns = indexer.get("hosts")
    if (
        not isinstance(users_ns, dict)
        or not isinstance(hosts_ns, dict)
        or not isinstance(users_ns.get("entities"), (list, tuple))
        or not isinstance(hosts_ns.get("entities"), (list, tuple))
    ):
        raise ValueError(
            f"Unverifiable graph state ({source_desc}): missing entity vocabulary lists."
        )
    indexed_users_len = len(users_ns["entities"])
    indexed_hosts_len = len(hosts_ns["entities"])

    edge_history = data["edge_history"]
    if not isinstance(edge_history, dict) or edge_history.get("compact_monotonic") is not True:
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "edge_history must be a compact_monotonic=True dict."
        )
    if "max_recorded_time" not in edge_history or not _is_finite_real_number(
        edge_history["max_recorded_time"]
    ):
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "edge_history.max_recorded_time is missing or non-finite."
        )
    edge_max_time = float(edge_history["max_recorded_time"])
    if edge_max_time >= TEST_START_TIME:
        raise ValueError(
            f"Test-period or later history prohibited in Phase 7.1 ({source_desc}): "
            f"edge_history.max_recorded_time={edge_max_time} >= "
            f"TEST_START_TIME ({TEST_START_TIME})."
        )

    stores = edge_history.get("stores")
    if not isinstance(stores, dict):
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "edge_history.stores is missing."
        )

    total_store_edges = 0
    max_store_last_seen: float | None = None
    for rel_key in ("R1", "R2", "R3"):
        store = stores.get(rel_key)
        if not isinstance(store, dict):
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"missing relation store '{rel_key}'."
            )
        for req_s_key in ("size", "src_id", "dst_id", "count", "first_seen", "last_seen"):
            if req_s_key not in store:
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    f"relation store '{rel_key}' missing '{req_s_key}'."
                )
        raw_size = store["size"]
        if isinstance(raw_size, bool) or not isinstance(raw_size, (int, np.integer)):
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"invalid size in relation store '{rel_key}'."
            )
        s = int(raw_size)
        if s < 0:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"negative size in relation store '{rel_key}'."
            )
        first_arr = np.asarray(store["first_seen"], dtype=np.float64)
        last_arr = np.asarray(store["last_seen"], dtype=np.float64)
        if first_arr.ndim != 1 or last_arr.ndim != 1 or len(first_arr) < s or len(last_arr) < s:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"corrupted timestamp arrays in relation store '{rel_key}'."
            )
        if s > 0:
            f_slice = first_arr[:s]
            l_slice = last_arr[:s]
            if not (np.all(np.isfinite(f_slice)) and np.all(np.isfinite(l_slice))):
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    f"non-finite edge timestamps in relation store '{rel_key}'."
                )
            min_f = float(f_slice.min())
            max_l = float(l_slice.max())
            if min_f < 0.0:
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    f"negative edge timestamp {min_f} in relation store '{rel_key}'."
                )
            if max_l >= TEST_START_TIME or float(f_slice.max()) >= TEST_START_TIME:
                raise ValueError(
                    f"Test-period or later edge history prohibited in Phase 7.1 ({source_desc}): "
                    f"relation '{rel_key}' contains timestamp >= TEST_START_TIME "
                    f"({TEST_START_TIME})."
                )
            if bool(np.any(f_slice > l_slice)):
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    f"relation '{rel_key}' has first_seen > last_seen."
                )
            total_store_edges += s
            max_store_last_seen = max_l if max_store_last_seen is None else max(
                max_store_last_seen, max_l
            )

    triple_history = data["triple_history"]
    if not isinstance(triple_history, dict):
        raise ValueError(
            f"Unverifiable graph-state temporal integrity ({source_desc}): "
            "triple_history must be a dict."
        )
    max_triple_t: float | None = None
    for t_raw in triple_history.values():
        if not _is_finite_real_number(t_raw):
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "non-finite timestamp in triple_history."
            )
        t_f = float(t_raw)
        if t_f < 0.0:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"negative timestamp {t_f} in triple_history."
            )
        if t_f >= TEST_START_TIME:
            raise ValueError(
                f"Test-period or later triple history prohibited in Phase 7.1 ({source_desc}): "
                f"triple timestamp {t_f} >= TEST_START_TIME ({TEST_START_TIME})."
            )
        max_triple_t = t_f if max_triple_t is None else max(max_triple_t, t_f)

    has_history = (
        gen_i > 0
        or nu_i > 0
        or nh_i > 0
        or total_store_edges > 0
        or len(triple_history) > 0
        or indexed_users_len > 0
        or indexed_hosts_len > 0
    )

    if not has_history:
        if last_committed != -1.0 or edge_max_time != -1.0:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "empty graph state has non-initial timestamps."
            )
    else:
        if last_committed < 0.0 or edge_max_time < 0.0:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "non-empty graph state lacks valid committed temporal watermark (< 0)."
            )
        if abs(last_committed - edge_max_time) > 1e-6:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"last_committed_time={last_committed} disagrees with "
                f"edge_history.max_recorded_time={edge_max_time}."
            )
        if total_store_edges == 0 or max_store_last_seen is None:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "non-empty graph metadata has zero edge records to corroborate timestamp."
            )
        if abs(max_store_last_seen - last_committed) > 1e-6:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"max per-edge last_seen={max_store_last_seen} disagrees with "
                f"last_committed_time={last_committed}."
            )
        if max_triple_t is not None and max_triple_t > last_committed + 1e-6:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"triple_history max timestamp {max_triple_t} exceeds "
                f"last_committed_time={last_committed}."
            )

    if "temporal_provenance" in data:
        tp = data["temporal_provenance"]
        if not isinstance(tp, dict):
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "temporal_provenance must be a dict."
            )
        if "strict_pre_test" in tp and tp["strict_pre_test"] is not True:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                "temporal_provenance.strict_pre_test is not True."
            )
        if "test_start_time" in tp and int(tp["test_start_time"]) != TEST_START_TIME:
            raise ValueError(
                f"Unverifiable graph-state temporal integrity ({source_desc}): "
                f"temporal_provenance.test_start_time={tp['test_start_time']} != {TEST_START_TIME}."
            )
        if "max_timestamp" in tp:
            if not _is_finite_real_number(tp["max_timestamp"]):
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    "non-finite temporal_provenance.max_timestamp."
                )
            tp_max = float(tp["max_timestamp"])
            if tp_max >= TEST_START_TIME:
                raise ValueError(
                    f"Test-period or later provenance prohibited in Phase 7.1 ({source_desc}): "
                    f"temporal_provenance.max_timestamp={tp_max} >= {TEST_START_TIME}."
                )
            if abs(tp_max - last_committed) > 1e-6:
                raise ValueError(
                    f"Unverifiable graph-state temporal integrity ({source_desc}): "
                    f"temporal_provenance.max_timestamp={tp_max} disagrees with "
                    f"last_committed_time={last_committed}."
                )


def _extract_raw_item_timestamp(raw_item: Any) -> int | None:
    """Extract timestamp from AuthEvent, AuthRecord, or valid raw LANL string line."""
    if isinstance(raw_item, AuthEvent):
        return int(raw_item.time) if raw_item.time >= 0 else None
    if isinstance(raw_item, AuthRecord):
        return int(raw_item.time) if raw_item.time >= 0 else None
    if isinstance(raw_item, str):
        parsed = parse_line(raw_item)
        if isinstance(parsed, AuthRecord):
            return int(parsed.time)
    return None


def _guard_raw_record_iterable(
    source: Iterable[Any],
    *,
    max_time_bound: int | None,
    enforce_chronological: bool = True,
) -> Iterator[Any]:
    """Inspect upstream timestamps before records enter ChronologicalEventIterator.

    Ensures any record falling inside D4 Test [1036800, 1296000) raises immediately
    (even non-LogOn records such as LogOff) when no upper cut precedes Test, and stops
    upstream emission cleanly before max_time_bound when explicitly bounded.
    Note: The parser inspects record timestamps at the stream boundary to identify split
    membership; Test records are never forwarded, staged, sampled, scored, or committed.
    """
    prev_t = -1
    for item in source:
        t_val = _extract_raw_item_timestamp(item)
        if t_val is not None:
            if enforce_chronological and prev_t >= 0 and t_val < prev_t:
                yield item
                continue
            if max_time_bound is not None and t_val >= max_time_bound:
                return
            _validate_event_not_in_test(t_val)
            prev_t = t_val
        yield item


class TemporalInferenceEngine:
    """Strictly causal, label-free GNN inference engine with bounded alert retention."""

    def __init__(
        self,
        predictor: CheckpointPredictor,
        *,
        batch_size: int = 128,
        e_subbatch_target: int | None = 90_000,
        emergency_max_nodes: int | None = None,
        emergency_max_edges: int | None = None,
        seed: int | None = None,
        empty_cache_frequency: int = 100,
        sampler: HeteroNeighborSampler | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if e_subbatch_target is not None and e_subbatch_target <= 0:
            raise ValueError(f"e_subbatch_target must be positive, got {e_subbatch_target}.")
        if empty_cache_frequency < 0:
            raise ValueError(
                f"empty_cache_frequency must be non-negative, got {empty_cache_frequency}."
            )

        self.predictor = predictor
        self.batch_size = int(batch_size)
        self.e_subbatch_target = (
            int(e_subbatch_target) if e_subbatch_target is not None else None
        )
        self.emergency_max_nodes = emergency_max_nodes
        self.emergency_max_edges = emergency_max_edges
        self.seed = int(seed) if seed is not None else int(predictor.config.seed)
        self.empty_cache_frequency = int(empty_cache_frequency)
        self.sampler = (
            sampler
            if sampler is not None
            else HeteroNeighborSampler(
                fanout=list(predictor.config.fanout),
                max_nodes=None,
                max_edges=None,
                seed=self.seed,
            )
        )

    @staticmethod
    def restore_tracker(
        initial_graph_state: str | Path | dict[str, Any] | TemporalGraphTracker | None = None,
        *,
        prefix_history_source: str | Path | Iterable[Any] | BinaryEventBatchIterator | None = None,
        prefix_min_time: int = 0,
        prefix_max_time: int | None = None,
        prefix_batch_size: int = 128,
        freeze_after_prefix: bool = False,
    ) -> TemporalGraphTracker:
        """Restore or reconstruct causal pre-inference graph state without Red Team labels."""
        if initial_graph_state is not None:
            if isinstance(initial_graph_state, TemporalGraphTracker):
                if not initial_graph_state.compact_mode:
                    raise ValueError(
                        "TemporalInferenceEngine requires TemporalGraphTracker(compact_mode=True)."
                    )
                if initial_graph_state.staged_event_count != 0:
                    raise ValueError(
                        "Cannot restore TemporalGraphTracker with uncommitted staged events."
                    )
                state_dict = initial_graph_state.to_state_dict()
                _validate_restored_state_temporal_integrity(
                    state_dict, source_desc="in-memory TemporalGraphTracker"
                )
                return TemporalGraphTracker.from_state_dict(state_dict)
            if isinstance(initial_graph_state, dict):
                _validate_restored_state_temporal_integrity(
                    initial_graph_state, source_desc="state dict"
                )
                return TemporalGraphTracker.from_state_dict(initial_graph_state)
            state_path = Path(initial_graph_state)
            if not state_path.exists():
                raise FileNotFoundError(f"Initial graph state file not found: {state_path}")
            state_dict = torch.load(state_path, map_location="cpu", weights_only=False)
            if not isinstance(state_dict, dict):
                raise ValueError(
                    f"Invalid graph state payload in '{state_path}': expected dict."
                )
            _validate_restored_state_temporal_integrity(
                state_dict, source_desc=f"serialized state '{state_path}'"
            )
            return TemporalGraphTracker.from_state_dict(state_dict)

        tracker = TemporalGraphTracker(compact_mode=True)
        if prefix_history_source is None:
            return tracker

        if isinstance(prefix_history_source, BinaryEventBatchIterator):
            if prefix_history_source.split == "test":
                raise ValueError("Test partition evaluation/replay is prohibited in Phase 7.1.")
            _validate_no_test_partition_bounds(
                prefix_history_source.min_time, prefix_history_source.max_time
            )
            cache_to_u = np.full(len(prefix_history_source.users), -1, dtype=np.int64)
            cache_to_h = np.full(len(prefix_history_source.hosts), -1, dtype=np.int64)
            for vec_slice in prefix_history_source.iter_vectorized_timestamp_slices(
                max_batch_size=prefix_batch_size
            ):
                _validate_event_not_in_test(vec_slice.timestamp)
                resolve_vectorized_slice_entities(
                    tracker=tracker,
                    cache_users=prefix_history_source.users,
                    cache_hosts=prefix_history_source.hosts,
                    cache_to_tracker_u=cache_to_u,
                    cache_to_tracker_h=cache_to_h,
                    vec_slice=vec_slice,
                )
                if vec_slice.is_last_for_timestamp:
                    tracker.commit_timestamp_batch(vec_slice.timestamp)
        else:
            eff_max = TEST_START_TIME if prefix_max_time is None else int(prefix_max_time)
            _validate_no_test_partition_bounds(prefix_min_time, eff_max)
            raw_prefix_src: Any = (
                (rec for _, rec in iter_auth(prefix_history_source))
                if isinstance(prefix_history_source, (str, Path))
                else prefix_history_source
            )
            guarded_prefix = _guard_raw_record_iterable(
                raw_prefix_src,
                max_time_bound=eff_max,
                enforce_chronological=True,
            )
            it = ChronologicalEventIterator(
                source=guarded_prefix,
                min_time=prefix_min_time,
                max_time=eff_max,
                enforce_chronological=True,
            ).iter_timestamp_batches(max_batch_size=prefix_batch_size)
            for ts, ev_list, is_last in it:
                _validate_event_not_in_test(ts)
                for _, ev in ev_list:
                    tracker.stage_event(
                        t=ts,
                        user=ev.src_user,
                        src_host=ev.src_computer,
                        dst_host=ev.dst_computer,
                    )
                if is_last:
                    tracker.commit_timestamp_batch(ts)

        if freeze_after_prefix:
            tracker.indexer.freeze_training_vocabulary()
        return tracker

    @staticmethod
    def _is_user_cold_before_commit(tracker: TemporalGraphTracker, user: str) -> bool:
        uid = tracker.indexer.lookup_user(user)
        if uid is None:
            return True
        return int(tracker.get_user_structural_features(uid)[2]) == 0

    @staticmethod
    def _is_host_cold_before_commit(tracker: TemporalGraphTracker, host: str) -> bool:
        hid = tracker.indexer.lookup_host(host)
        if hid is None:
            return True
        return int(tracker.get_host_structural_features(hid)[2]) == 0

    def _iter_inference_chunks(
        self,
        event_source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
        tracker: TemporalGraphTracker,
        *,
        min_time: int | None,
        max_time: int | None,
        max_events: int | None,
        stats_state: dict[str, Any],
    ) -> Iterator[
        tuple[
            float,
            np.ndarray,
            list[AuthEvent],
            list[int | None],
            tuple[list[bool], list[bool], list[bool]],
            bool,
        ]
    ]:
        """Yield timestamp-aligned candidate chunks without mutating G_<t before scoring.

        When ``max_events`` is provided, it acts as a timestamp-atomic upper bound:
        once an equal-timestamp group is started, every slice belonging to that
        timestamp is emitted and committed together, stopping cleanly before the next
        timestamp once ``emitted >= max_events``.
        """
        max_events_int: int | None = int(max_events) if max_events is not None else None
        if max_events_int is not None and max_events_int < 0:
            raise ValueError(f"max_events must be non-negative, got {max_events_int}.")
        if max_events_int == 0:
            stats_state["stopped_by_max_events"] = True
            return

        if isinstance(event_source, BinaryEventBatchIterator):
            if event_source.split == "test":
                raise ValueError("Test partition evaluation is prohibited in Phase 7.1.")
            _validate_no_test_partition_bounds(event_source.min_time, event_source.max_time)

            cache_to_u = np.full(len(event_source.users), -1, dtype=np.int64)
            cache_to_h = np.full(len(event_source.hosts), -1, dtype=np.int64)
            emitted = 0
            prev_ts_complete = True
            for vec_slice in event_source.iter_vectorized_timestamp_slices(
                max_batch_size=self.batch_size
            ):
                ts = vec_slice.timestamp
                _validate_event_not_in_test(ts)
                if min_time is not None and ts < min_time:
                    continue
                if max_time is not None and ts >= max_time:
                    break
                if max_events_int is not None and prev_ts_complete and emitted >= max_events_int:
                    stats_state["stopped_by_max_events"] = True
                    break

                u_cids = vec_slice.u_ids
                s_cids = vec_slice.s_ids
                d_cids = vec_slice.d_ids
                cold_u_flags = [
                    self._is_user_cold_before_commit(tracker, event_source.users[int(cid)])
                    for cid in u_cids.tolist()
                ]
                cold_s_flags = [
                    self._is_host_cold_before_commit(tracker, event_source.hosts[int(cid)])
                    for cid in s_cids.tolist()
                ]
                cold_d_flags = [
                    self._is_host_cold_before_commit(tracker, event_source.hosts[int(cid)])
                    for cid in d_cids.tolist()
                ]

                u_tids, s_tids, d_tids, u_strs, s_strs, d_strs = resolve_vectorized_slice_entities(
                    tracker=tracker,
                    cache_users=event_source.users,
                    cache_hosts=event_source.hosts,
                    cache_to_tracker_u=cache_to_u,
                    cache_to_tracker_h=cache_to_h,
                    vec_slice=vec_slice,
                )
                cand_triples_np = np.stack((u_tids, s_tids, d_tids), axis=1)
                t_int = int(ts)
                events_out = [
                    AuthEvent(
                        time=t_int,
                        src_user=u_s,
                        dst_user=u_s,
                        src_computer=s_s,
                        dst_computer=d_s,
                        auth_type="?",
                        logon_type="?",
                        orientation="LogOn",
                        result="Success",
                    )
                    for u_s, s_s, d_s in zip(u_strs, s_strs, d_strs, strict=True)
                ]
                line_nos: list[int | None] = [int(ln) for ln in vec_slice.line_nos.tolist()]
                n_ev = len(events_out)
                emitted += n_ev
                stats_state["binary_events_read"] += n_ev
                prev_ts_complete = bool(vec_slice.is_last_for_timestamp)
                yield (
                    ts,
                    cand_triples_np,
                    events_out,
                    line_nos,
                    (cold_u_flags, cold_s_flags, cold_d_flags),
                    vec_slice.is_last_for_timestamp,
                )
            return

        eff_min = 0 if min_time is None else int(min_time)
        upper_bound: int | None = None
        if max_time is not None:
            eff_max = int(max_time)
            _validate_no_test_partition_bounds(eff_min, eff_max)
            upper_bound = eff_max
        else:
            if eff_min < 0:
                raise ValueError(f"min_time cannot be negative, got {eff_min}.")
            _validate_event_not_in_test(eff_min)
            # Let streamed events reach the pre-iterator guard so any Test-partition
            # timestamp (LogOn or LogOff) raises immediately rather than being silently ignored.
            eff_max = 1 << 60

        raw_report: ValidationReport | None = None
        phys_line_queue: deque[tuple[int, int]] | None = None
        if isinstance(event_source, (str, Path)):
            src_path = Path(event_source)
            if not src_path.exists():
                raise FileNotFoundError(f"Inference input file not found: {src_path}")
            raw_report = ValidationReport()
            phys_line_queue = deque()

            def _raw_record_stream() -> Iterator[AuthRecord]:
                assert phys_line_queue is not None
                prev_t = -1
                seq_idx = 0
                for phys_ln, rec in iter_auth(src_path, report=raw_report):
                    t_rec = int(rec.time)
                    if prev_t >= 0 and t_rec < prev_t:
                        _validate_event_not_in_test(t_rec)
                        seq_idx += 1
                        phys_line_queue.append((seq_idx, int(phys_ln)))
                        yield rec
                        continue
                    if upper_bound is not None and t_rec >= upper_bound:
                        return
                    _validate_event_not_in_test(t_rec)
                    prev_t = t_rec
                    seq_idx += 1
                    phys_line_queue.append((seq_idx, int(phys_ln)))
                    yield rec

            chron_source: Any = _raw_record_stream()
        else:
            chron_source = _guard_raw_record_iterable(
                event_source,
                max_time_bound=upper_bound,
                enforce_chronological=True,
            )

        chron_it = ChronologicalEventIterator(
            source=chron_source,
            min_time=eff_min,
            max_time=eff_max,
            enforce_chronological=True,
            max_events=None,
        )
        stats_state["chron_it"] = chron_it
        stats_state["raw_report"] = raw_report

        emitted = 0
        prev_ts_complete = True
        for timestamp, event_list, is_last_for_timestamp in chron_it.iter_timestamp_batches(
            max_batch_size=self.batch_size
        ):
            _validate_event_not_in_test(timestamp)
            if max_events_int is not None and prev_ts_complete and emitted >= max_events_int:
                stats_state["stopped_by_max_events"] = True
                break
            n_cand = len(event_list)
            cand_triples_np = np.empty((n_cand, 3), dtype=np.int64)
            events_out: list[AuthEvent] = []
            line_nos: list[int | None] = []
            cold_u_flags: list[bool] = []
            cold_s_flags: list[bool] = []
            cold_d_flags: list[bool] = []

            for idx, (ln, ev) in enumerate(event_list):
                cold_u_flags.append(self._is_user_cold_before_commit(tracker, ev.src_user))
                cold_s_flags.append(self._is_host_cold_before_commit(tracker, ev.src_computer))
                cold_d_flags.append(self._is_host_cold_before_commit(tracker, ev.dst_computer))

                u_id = tracker.indexer.intern_user(ev.src_user)
                s_id = tracker.indexer.intern_host(ev.src_computer)
                d_id = tracker.indexer.intern_host(ev.dst_computer)
                tracker.stage_event(
                    t=timestamp,
                    user=ev.src_user,
                    src_host=ev.src_computer,
                    dst_host=ev.dst_computer,
                )
                cand_triples_np[idx, 0] = u_id
                cand_triples_np[idx, 1] = s_id
                cand_triples_np[idx, 2] = d_id
                events_out.append(ev)
                seq = int(ln)
                resolved_ln = seq
                if phys_line_queue is not None:
                    while phys_line_queue and phys_line_queue[0][0] < seq:
                        phys_line_queue.popleft()
                    if phys_line_queue and phys_line_queue[0][0] == seq:
                        _, resolved_ln = phys_line_queue.popleft()
                line_nos.append(resolved_ln)

            emitted += n_cand
            stats_state["chron_events_emitted"] += n_cand
            prev_ts_complete = bool(is_last_for_timestamp)
            yield (
                timestamp,
                cand_triples_np,
                events_out,
                line_nos,
                (cold_u_flags, cold_s_flags, cold_d_flags),
                is_last_for_timestamp,
            )

    def run(
        self,
        event_source: str | Path | Iterable[Any] | BinaryEventBatchIterator,
        *,
        initial_graph_state: str | Path | dict[str, Any] | TemporalGraphTracker | None = None,
        prefix_history_source: str | Path | Iterable[Any] | BinaryEventBatchIterator | None = None,
        prefix_min_time: int = 0,
        prefix_max_time: int | None = None,
        freeze_after_prefix: bool = False,
        min_time: int | None = None,
        max_time: int | None = None,
        max_events: int | None = None,
        budgets_per_day: Sequence[int] = DEFAULT_ALERT_BUDGETS_PER_DAY,
        output_jsonl_path: str | Path | None = None,
        output_k: int | None = None,
        output_metrics_path: str | Path | None = None,
        prune_threshold: int | None = None,
    ) -> InferenceRunResult:
        """Execute causal label-free GNN scoring, bounded ranking, and optional JSONL export."""
        t0 = time.perf_counter()
        if self.predictor.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.predictor.device)

        tracker = self.restore_tracker(
            initial_graph_state=initial_graph_state,
            prefix_history_source=prefix_history_source,
            prefix_min_time=prefix_min_time,
            prefix_max_time=prefix_max_time,
            prefix_batch_size=self.batch_size,
            freeze_after_prefix=freeze_after_prefix,
        )
        alert_buffer = TopKAlertBuffer(
            budgets_per_day=budgets_per_day,
            prune_threshold=prune_threshold,
        )
        self.sampler.reset_metrics()
        self.sampler.begin_epoch(self.predictor.checkpoint.epoch)

        if max_events is not None and int(max_events) < 0:
            raise ValueError(f"max_events must be non-negative, got {max_events}.")

        stats_state: dict[str, Any] = {
            "binary_events_read": 0,
            "chron_events_emitted": 0,
            "stopped_by_max_events": False,
            "chron_it": None,
            "raw_report": None,
        }

        metrics = InferenceMetrics(
            model_architecture=self.predictor.model_architecture,
            checkpoint_path=str(self.predictor.checkpoint_path),
            checkpoint_sha256=self.predictor.checkpoint_sha256,
            checkpoint_schema_version=self.predictor.checkpoint.schema_version,
            checkpoint_epoch=int(self.predictor.checkpoint.epoch),
            standardizer_sha256=self.predictor.standardizer_sha256,
            device=str(self.predictor.device),
            max_events_limit=int(max_events) if max_events is not None else None,
        )

        cold_users_seen: set[str] = set()
        cold_hosts_seen: set[str] = set()
        active_chunk_ts: float | None = None
        chunk_idx_at_t = 0
        stream_seq = 0

        for (
            timestamp,
            cand_triples_np,
            events_out,
            line_nos,
            (cold_u_flags, cold_s_flags, cold_d_flags),
            is_last_for_timestamp,
        ) in self._iter_inference_chunks(
            event_source=event_source,
            tracker=tracker,
            min_time=min_time,
            max_time=max_time,
            max_events=max_events,
            stats_state=stats_state,
        ):
            if active_chunk_ts is None or timestamp != active_chunk_ts:
                active_chunk_ts = timestamp
                chunk_idx_at_t = 0
            current_chunk_idx = chunk_idx_at_t

            n_cand = int(cand_triples_np.shape[0])
            if n_cand > 0:
                metrics.batches_processed += 1
                for sub_indices, subgraph in sample_subbatches_with_midpoint_split(
                    items=range(n_cand),
                    sampler=self.sampler,
                    build_seeds_fn=lambda sub_idx, c=cand_triples_np: (
                        build_seeds_from_slice_np(sub_idx, c)
                    ),
                    query_time=timestamp,
                    full_graph=None,
                    tracker=tracker,
                    e_subbatch_target=self.e_subbatch_target,
                    emergency_max_nodes=self.emergency_max_nodes,
                    emergency_max_edges=self.emergency_max_edges,
                    chunk_index=current_chunk_idx,
                ):
                    sg_data = subgraph.subgraph_data
                    if isinstance(sub_indices, range) and sub_indices.step == 1:
                        lo, hi = sub_indices.start, sub_indices.stop
                        cand_global = torch.from_numpy(cand_triples_np[lo:hi])
                        idx_iter: Iterable[int] = range(lo, hi)
                    else:
                        idx_list = list(sub_indices)
                        cand_global = torch.from_numpy(cand_triples_np[idx_list])
                        idx_iter = idx_list

                    local_triples = map_triples_to_local(
                        sg_data[NODE_USER].node_id,
                        sg_data[NODE_HOST].node_id,
                        cand_global,
                        role_prefix="Inference candidate",
                    )
                    s_compat_t, s_anom_t = self.predictor.score_subgraph(
                        subgraph,
                        local_triples[:, 0].contiguous(),
                        local_triples[:, 1].contiguous(),
                        local_triples[:, 2].contiguous(),
                    )
                    compat_list = s_compat_t.detach().cpu().tolist()
                    anom_list = s_anom_t.detach().cpu().tolist()
                    metrics.subbatches_processed += 1

                    for row_i, compat_val, anom_val in zip(
                        idx_iter, compat_list, anom_list, strict=True
                    ):
                        ev = events_out[row_i]
                        cu = cold_u_flags[row_i]
                        cs = cold_s_flags[row_i]
                        cd = cold_d_flags[row_i]
                        if cu:
                            metrics.cold_start_user_events += 1
                            cold_users_seen.add(ev.src_user)
                        if cs:
                            metrics.cold_start_src_host_events += 1
                            cold_hosts_seen.add(ev.src_computer)
                        if cd:
                            metrics.cold_start_dst_host_events += 1
                            cold_hosts_seen.add(ev.dst_computer)
                        if cu or cs or cd:
                            metrics.cold_start_events_total += 1

                        compat_f = float(compat_val)
                        anom_f = float(anom_val)
                        if not (math.isfinite(compat_f) and math.isfinite(anom_f)):
                            raise ValueError(
                                f"Non-finite inference score: compat={compat_f}, anom={anom_f}."
                            )

                        base_scored = ScoredEvent.from_event(
                            event=ev,
                            model_name=self.predictor.model_name,
                            score=anom_f,
                            score_direction=SCORE_DIRECTION,
                        )
                        alert = InferenceAlert(
                            time=base_scored.time,
                            day_index=time_to_day(base_scored.time),
                            split=get_split_partition(base_scored.time),
                            src_user=ev.src_user,
                            dst_user=ev.dst_user,
                            src_computer=ev.src_computer,
                            dst_computer=ev.dst_computer,
                            auth_type=ev.auth_type,
                            logon_type=ev.logon_type,
                            orientation=ev.orientation,
                            result=ev.result,
                            modality_mask=base_scored.modality_mask,
                            event_id=base_scored.event_id,
                            model_name=self.predictor.model_name,
                            model_architecture=self.predictor.model_architecture,
                            checkpoint_path=str(self.predictor.checkpoint_path),
                            checkpoint_sha256=self.predictor.checkpoint_sha256,
                            checkpoint_schema_version=self.predictor.checkpoint.schema_version,
                            checkpoint_epoch=int(self.predictor.checkpoint.epoch),
                            compatibility_score=compat_f,
                            anomaly_score=anom_f,
                            score_direction=SCORE_DIRECTION,
                            stream_seq=stream_seq,
                            line_no=line_nos[row_i],
                            is_cold_start_user=cu,
                            is_cold_start_src_host=cs,
                            is_cold_start_dst_host=cd,
                        )
                        alert_buffer.add(alert)
                        stream_seq += 1
                        metrics.scored_events += 1

                    if (
                        self.empty_cache_frequency > 0
                        and metrics.subbatches_processed % self.empty_cache_frequency == 0
                        and self.predictor.device.type == "cuda"
                        and torch.cuda.is_available()
                    ):
                        torch.cuda.empty_cache()

            chunk_idx_at_t += 1
            if is_last_for_timestamp:
                tracker.commit_timestamp_batch(timestamp)
                metrics.timestamps_committed += 1
                active_chunk_ts = None
                chunk_idx_at_t = 0

        alert_buffer.finalize()

        raw_rep = stats_state["raw_report"]
        chron_it = stats_state["chron_it"]
        metrics.stopped_by_max_events = bool(stats_state["stopped_by_max_events"])
        if isinstance(event_source, BinaryEventBatchIterator):
            bin_n = int(stats_state["binary_events_read"])
            metrics.total_input_events = bin_n
            metrics.eligible_logon_events = bin_n
        elif chron_it is not None:
            if raw_rep is not None:
                metrics.total_input_events = int(raw_rep.lines_read)
                metrics.rejected_or_invalid_events = int(
                    raw_rep.invalid + chron_it.metrics.skipped_malformed
                )
                reasons = dict(raw_rep.reasons)
                for rk, rv in chron_it.metrics.malformed_reasons.items():
                    reasons[rk] = reasons.get(rk, 0) + rv
                metrics.rejected_reasons = reasons
            else:
                metrics.total_input_events = int(chron_it.metrics.total_records_read)
                metrics.rejected_or_invalid_events = int(chron_it.metrics.skipped_malformed)
                metrics.rejected_reasons = dict(chron_it.metrics.malformed_reasons)
            metrics.eligible_logon_events = int(stats_state["chron_events_emitted"])
            metrics.skipped_non_logon_events = int(chron_it.metrics.skipped_non_logon)

        elapsed = time.perf_counter() - t0
        metrics.unique_cold_start_users = len(cold_users_seen)
        metrics.unique_cold_start_hosts = len(cold_hosts_seen)
        metrics.midpoint_subbatch_splits = int(self.sampler.metrics.subbatch_split_events)
        metrics.evicted_low_score_events = int(alert_buffer.evicted_count)
        metrics.daily_candidate_counts = alert_buffer.daily_candidate_counts
        metrics.daily_alert_counts = alert_buffer.daily_alert_counts
        metrics.retained_alerts = sum(metrics.daily_alert_counts.values())
        metrics.duration_seconds = elapsed
        metrics.throughput_events_per_sec = (
            float(metrics.scored_events) / elapsed if elapsed > 0.0 else 0.0
        )
        metrics.peak_rss_mb = get_peak_ram_mb()
        if self.predictor.device.type == "cuda" and torch.cuda.is_available():
            metrics.peak_gpu_memory_mb = float(
                torch.cuda.max_memory_allocated(self.predictor.device)
            ) / (1024.0 * 1024.0)

        out_jsonl: Path | None = None
        if output_jsonl_path is not None:
            out_jsonl = alert_buffer.export_jsonl(output_jsonl_path, k=output_k)

        out_metrics: Path | None = None
        if output_metrics_path is not None:
            payload: dict[str, Any] = {
                "phase": "7.1",
                "finished_at_utc": utc_now_iso(),
                "test_partition_protected": True,
                "labels_used": False,
                "budgets_per_day": list(alert_buffer.budgets_per_day),
                "output_k": output_k if output_k is not None else alert_buffer.k_max,
                "metrics": metrics.to_dict(),
                "output_jsonl_path": str(out_jsonl) if out_jsonl is not None else None,
            }
            out_metrics = write_json_atomic(output_metrics_path, payload)

        return InferenceRunResult(
            alerts_buffer=alert_buffer,
            metrics=metrics,
            tracker=tracker,
            jsonl_path=out_jsonl,
            metrics_path=out_metrics,
        )
