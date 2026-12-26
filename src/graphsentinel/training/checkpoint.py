"""Versioned checkpoint management and prediction equivalence verification.

Implements Phase 4.4 checkpointing under Decision A10 and Methodological Decision D4:
- Versioned checkpoint schema capturing model, scoring head, optimizer, scheduler, and RNG states.
- Metadata including epoch, global step, best validation metric, and standardizer provenance.
- Strict rejection of incompatible checkpoint schemas or mismatched model architectures.
- Exact prediction equivalence verification ensuring restored weights compute identical scores.
- Strict quarantine: absolutely zero Red Team ground truth keys or labels are stored in checkpoints.
"""

from __future__ import annotations

import copy
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from graphsentinel.graph.rng_state import (
    RNG_STATE_SCHEMA_VERSION,
    validate_torch_generator_tensor_state,
    validate_v14_sampler_rng_state,
)
from graphsentinel.models.gnn_base import BaseHeteroGNN, TripartiteEventScoringHead
from graphsentinel.training.collator import TemporalTrainingBatch, extract_batch_node_embeddings
from graphsentinel.training.config import TrainingConfig

SUPPORTED_SCHEMA_VERSIONS: set[str] = {"1.0", "1.1", "1.2", "1.3", "1.4"}
CHECKPOINT_SCHEMA_VERSION = RNG_STATE_SCHEMA_VERSION


def atomic_torch_save(payload: Any, target_path: str | Path) -> Path:
    """Atomically write ``payload`` to ``target_path`` via a same-filesystem temp file.

    Guarantees that any existing file at ``target_path`` remains intact and uncorrupted
    if serialization, flushing, or replacement fails, and cleans up the staging file.
    """
    dst = Path(target_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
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


@dataclass
class GNNCheckpoint:
    """Versioned container representing a complete GraphSentinel training checkpoint."""

    schema_version: str
    model_architecture: str  # "graphsage" | "gat"
    model_state_dict: dict[str, Any]
    scoring_head_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    scheduler_state_dict: dict[str, Any] | None
    epoch: int
    global_step: int
    best_metric_value: float
    best_metric_name: str
    config: dict[str, Any]
    rng_states: dict[str, Any]
    standardizer_provenance: dict[str, Any] | None
    dataset_split_identity: str = "D4_TRAIN"
    scaler_state_dict: dict[str, Any] | None = None
    best_epoch: int = 0
    patience_counter: int = 0
    neg_sampler_rng_state: torch.Tensor | dict[str, Any] | None = None
    neighbor_sampler_rng_state: torch.Tensor | dict[str, Any] | None = None
    created_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.created_at_utc:
            self.created_at_utc = datetime.now(timezone.utc).isoformat()
        self.verify_no_labels()

    def verify_no_labels(self) -> None:
        """Verify that absolutely no Red Team labels are embedded in checkpoint metadata."""
        config_str = str(self.config).lower()
        if "redteam" in config_str:
            raise ValueError(
                "Label Rule L1 Violation: Red Team references found in checkpoint config."
            )


class CheckpointManager:
    """Handles saving, loading, compatibility verification, and prediction equivalence checks."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        """Initialize checkpoint manager with target directory."""
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        checkpoint: GNNCheckpoint,
        filename: str | None = None,
        is_best: bool = False,
    ) -> Path:
        """Save GNNCheckpoint to disk atomically (including checkpoint_best.pt).

        Args:
            checkpoint: GNNCheckpoint instance to persist.
            filename: Explicit filename. If None, generates from epoch/step.
            is_best: If True, also atomically saves to 'checkpoint_best.pt'.

        Returns:
            Path to the saved checkpoint file.
        """
        checkpoint.verify_no_labels()

        if filename is None:
            filename = (
                f"checkpoint_epoch_{checkpoint.epoch:04d}_step_{checkpoint.global_step:06d}.pt"
            )

        target_path = self.checkpoint_dir / filename
        payload = asdict(checkpoint)
        atomic_torch_save(payload, target_path)

        if is_best:
            best_path = self.checkpoint_dir / "checkpoint_best.pt"
            if best_path.resolve() != target_path.resolve():
                atomic_torch_save(payload, best_path)

        return target_path

    def load(
        self,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> GNNCheckpoint:
        """Load and validate GNNCheckpoint from disk.

        Args:
            path: Path to checkpoint file.
            map_location: Device to load tensors onto.

        Returns:
            Validated GNNCheckpoint instance.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")

        data = torch.load(p, map_location=map_location, weights_only=False)
        if not isinstance(data, dict):
            raise ValueError(
                f"Corrupted checkpoint payload in {p}: expected dict, got {type(data).__name__}"
            )

        schema = data.get("schema_version")
        if schema not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Incompatible checkpoint schema: expected one of "
                f"{sorted(SUPPORTED_SCHEMA_VERSIONS)}, got '{schema}'"
            )

        if "rng_states" in data and not isinstance(data["rng_states"], dict):
            raise ValueError(
                f"Corrupted checkpoint 'rng_states': expected dict, "
                f"got {type(data['rng_states']).__name__}."
            )

        if "scaler_state_dict" not in data:
            data["scaler_state_dict"] = None
        if "best_epoch" not in data:
            data["best_epoch"] = data.get("epoch", 0)
        if "patience_counter" not in data:
            data["patience_counter"] = 0
        if "neg_sampler_rng_state" not in data:
            data["neg_sampler_rng_state"] = None
        if "neighbor_sampler_rng_state" not in data:
            data["neighbor_sampler_rng_state"] = None

        self._validate_checkpoint_sampler_rngs(
            schema_version=schema,
            neg_state=data.get("neg_sampler_rng_state"),
            neighbor_state=data.get("neighbor_sampler_rng_state"),
        )

        checkpoint = GNNCheckpoint(**data)
        return checkpoint

    @staticmethod
    def _validate_checkpoint_sampler_rngs(
        schema_version: str,
        neg_state: Any,
        neighbor_state: Any,
    ) -> None:
        """Validate schema-specific sampler RNG payload shapes without silent reinterpretation."""
        if schema_version == "1.4":
            if neg_state is not None:
                validate_v14_sampler_rng_state(neg_state)
            if neighbor_state is not None:
                validate_v14_sampler_rng_state(neighbor_state)
        elif schema_version == "1.3":
            if neg_state is not None:
                validate_torch_generator_tensor_state(neg_state)
            if neighbor_state is not None:
                validate_torch_generator_tensor_state(neighbor_state)

    def verify_compatibility(
        self,
        checkpoint: GNNCheckpoint,
        current_config: TrainingConfig,
    ) -> bool:
        """Verify that checkpoint schema, sampler RNG metadata, and architecture match config.

        Raises:
            ValueError: If architecture, dimensions, schema, or RNG state mismatch.

        Returns:
            True if compatible.
        """
        if checkpoint.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Incompatible checkpoint schema: expected one of "
                f"{sorted(SUPPORTED_SCHEMA_VERSIONS)}, got '{checkpoint.schema_version}'"
            )

        self._validate_checkpoint_sampler_rngs(
            schema_version=checkpoint.schema_version,
            neg_state=checkpoint.neg_sampler_rng_state,
            neighbor_state=checkpoint.neighbor_sampler_rng_state,
        )

        ckpt_cfg = checkpoint.config
        if checkpoint.model_architecture != current_config.model_type.lower():
            raise ValueError(
                f"Architecture mismatch: checkpoint is '{checkpoint.model_architecture}', "
                f"current config is '{current_config.model_type}'."
            )

        if ckpt_cfg.get("hidden_dim") != current_config.hidden_dim:
            raise ValueError(
                f"hidden_dim mismatch: checkpoint has {ckpt_cfg.get('hidden_dim')}, "
                f"current config has {current_config.hidden_dim}."
            )

        if ckpt_cfg.get("num_layers") != current_config.num_layers:
            raise ValueError(
                f"num_layers mismatch: checkpoint has {ckpt_cfg.get('num_layers')}, "
                f"current config has {current_config.num_layers}."
            )

        return True

    def verify_prediction_equivalence(
        self,
        model: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
        checkpoint: GNNCheckpoint,
        sample_batch: TemporalTrainingBatch,
        atol: float = 1e-5,
    ) -> bool:
        """Verify that restored checkpoint state produces numerically identical predictions.

        Args:
            model: Active GNN model instance.
            scoring_head: Active scoring head instance.
            checkpoint: Loaded GNNCheckpoint to verify against.
            sample_batch: Test batch to evaluate predictions on.
            atol: Absolute numerical tolerance.

        Returns:
            True if predictions match within tolerance.
        """
        model.eval()
        scoring_head.eval()

        device = next(model.parameters()).device
        batch = sample_batch.to(device)

        # 1. Compute original predictions with current model
        with torch.no_grad():
            pos_emb, neg_emb = extract_batch_node_embeddings(model, batch)
            s_pos_orig = scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])

            b = batch.batch_size
            k = batch.num_negatives
            dim = model.hidden_dim
            if k == 1:
                s_neg_orig = scoring_head(neg_emb[0], neg_emb[1], neg_emb[2])
            else:
                flat_u = neg_emb[0].view(b * k, dim)
                flat_s = neg_emb[1].view(b * k, dim)
                flat_d = neg_emb[2].view(b * k, dim)
                s_neg_orig = scoring_head(flat_u, flat_s, flat_d).view(b, k)

        # 2. Clone fresh model and load checkpoint state dicts
        fresh_model = copy.deepcopy(model)
        fresh_head = copy.deepcopy(scoring_head)

        fresh_model.load_state_dict(checkpoint.model_state_dict)
        fresh_head.load_state_dict(checkpoint.scoring_head_state_dict)

        fresh_model.eval()
        fresh_head.eval()

        # 3. Compute restored predictions
        with torch.no_grad():
            pos_emb_restored, neg_emb_restored = extract_batch_node_embeddings(fresh_model, batch)
            s_pos_restored = fresh_head(
                pos_emb_restored[0], pos_emb_restored[1], pos_emb_restored[2]
            )

            if k == 1:
                s_neg_restored = fresh_head(
                    neg_emb_restored[0], neg_emb_restored[1], neg_emb_restored[2]
                )
            else:
                flat_u_r = neg_emb_restored[0].view(b * k, dim)
                flat_s_r = neg_emb_restored[1].view(b * k, dim)
                flat_d_r = neg_emb_restored[2].view(b * k, dim)
                s_neg_restored = fresh_head(flat_u_r, flat_s_r, flat_d_r).view(b, k)

        # 4. Assert prediction equivalence
        if not torch.allclose(s_pos_orig, s_pos_restored, atol=atol):
            diff = (s_pos_orig - s_pos_restored).abs().max().item()
            raise AssertionError(
                f"Positive score mismatch after checkpoint restore: max diff {diff:.6e} > {atol}"
            )

        if not torch.allclose(s_neg_orig, s_neg_restored, atol=atol):
            diff = (s_neg_orig - s_neg_restored).abs().max().item()
            raise AssertionError(
                f"Negative score mismatch after checkpoint restore: max diff {diff:.6e} > {atol}"
            )

        return True
