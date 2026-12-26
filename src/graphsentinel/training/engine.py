"""Shared, reproducible GNN training engine for GraphSentinel.

Implements Phase 4.4 production-quality training engine under Decision A10 and Decision D4:
- Architecture-agnostic: shared identically by HeteroGraphSAGE and HeteroGAT.
- Contrastive MarginRankingLoss with gamma=1.0 (pushing observed logons above sampled-unobserved).
- Exact gradient accumulation and final partial accumulation handling.
- Finite loss and finite gradient checks with configurable gradient clipping.
- AMP (Automatic Mixed Precision) support with numerical safeguards.
- Checkpoint management (latest, best validation, resume) and RNG state capture.
- Early stopping based on validation metrics.
- Complete hardware safety checks and graceful out-of-memory diagnostics.
- Zero label leakage: completely quarantined from Red Team evaluation labels.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import BaseHeteroGNN, TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.models.loss import MarginRankingLoss
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
    GNNCheckpoint,
)
from graphsentinel.training.collator import TemporalTrainingBatch, extract_batch_node_embeddings
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.logger import TrainingLogger
from graphsentinel.training.optimizer import OptimizerManager
from graphsentinel.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    set_seed,
)
from graphsentinel.training.resources import ResourceMonitor
from graphsentinel.training.validator import ValidationEvaluator, ValidationResult


@dataclass
class TrainingRunResult:
    """Summary result of a complete training engine run."""

    model_architecture: str
    total_epochs_trained: int
    total_optimizer_steps: int
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    final_train_loss: float
    stopped_early: bool
    latest_checkpoint_path: Path | None
    best_checkpoint_path: Path | None
    training_duration_seconds: float
    history: list[dict[str, Any]]


class GNNTrainingEngine:
    """Production-grade GNN training engine shared by HeteroGraphSAGE and HeteroGAT."""

    def __init__(
        self,
        config: TrainingConfig,
        model: BaseHeteroGNN | None = None,
        scoring_head: TripartiteEventScoringHead | None = None,
        edge_standardizer: EdgeFeatureStandardizer | None = None,
        total_steps: int | None = None,
        neg_sampler: Any | None = None,
        neighbor_sampler: Any | None = None,
    ) -> None:
        """Initialize training engine with configuration and model components.

        Args:
            config: Validated TrainingConfig.
            model: Pre-instantiated BaseHeteroGNN (or instantiated automatically if None).
            scoring_head: Pre-instantiated TripartiteEventScoringHead (or instantiated if None).
            edge_standardizer: Optional pre-fitted frozen EdgeFeatureStandardizer.
            total_steps: Total anticipated optimizer steps across all epochs (for Cosine/Linear LR).
            neg_sampler: Optional NegativeSampler / TrainingNegativeGenerator for RNG persistence.
            neighbor_sampler: Optional HeteroNeighborSampler for RNG persistence.
        """
        self.config = config

        # 1. Reproducibility initialization
        self.seed_state = set_seed(self.config.seed, deterministic=self.config.deterministic)

        # 2. Hardware and device selection
        if self.config.device == "cuda" and not torch.cuda.is_available():
            # Graceful fallback to CPU if CUDA is not available on host
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(self.config.device)
        self.is_cuda = self.device.type == "cuda"

        # 3. Standardizer
        self.edge_standardizer = edge_standardizer
        if self.edge_standardizer is not None:
            self.edge_standardizer.to(self.device)
            self.edge_standardizer.eval()  # Strictly frozen during training

        # 4. Instantiate Model Architecture
        if model is not None:
            self.model = model
        else:
            self.model = self._create_model()
        self.model.to(self.device)

        # 5. Instantiate Scoring Head under Decision A10
        if scoring_head is not None:
            self.scoring_head = scoring_head
        else:
            self.scoring_head = TripartiteEventScoringHead(
                hidden_dim=self.config.hidden_dim,
                dropout=self.config.dropout,
                negative_slope=self.config.negative_slope,
            )
        self.scoring_head.to(self.device)

        # 6. Loss Objective (MarginRankingLoss with gamma=1.0)
        self.loss_fn = MarginRankingLoss(
            margin=self.config.margin,
            reduction="mean",
            negative_reduction="mean",
        )

        # 7. Optimizer, Scheduler & Gradient Accumulation Manager
        resolved_total_steps = (
            total_steps if total_steps is not None else self.config.total_optimizer_steps
        )
        self.resolved_total_steps = resolved_total_steps
        self.opt_manager = OptimizerManager(
            modules=[self.model, self.scoring_head],
            config=self.config,
            total_steps=resolved_total_steps,
        )

        # 8. Resource Monitoring
        self.resources = ResourceMonitor(
            device=self.device,
            max_vram_gb=self.config.max_vram_gb,
            max_ram_percent=self.config.max_ram_percent,
        )

        # 9. Checkpointing and Logging
        self.checkpoints = CheckpointManager(checkpoint_dir=self.config.checkpoint_dir)
        self.logger = TrainingLogger(
            log_dir=self.config.log_dir,
            experiment_name=f"{self.config.model_type}_train",
        )
        self.validator = ValidationEvaluator(budgets_per_day=self.config.eval_budgets)

        # 10. AMP Scaler (if enabled on CUDA)
        self.use_amp = self.config.use_amp and self.is_cuda
        self.scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda") if self.use_amp else None
        )

        # Sampler RNG hooks (persisted in v1.4 checkpoints)
        self.neg_sampler = neg_sampler
        self.neighbor_sampler = neighbor_sampler
        self._pending_neg_sampler_rng_state: Any | None = None
        self._pending_neighbor_sampler_rng_state: Any | None = None

        # State tracking
        self.current_epoch: int = 0
        self.global_step: int = 0
        self.best_metric_value: float = (
            -float("inf") if self.config.metric_mode == "max" else float("inf")
        )
        self.best_epoch: int = 0
        self.patience_counter: int = 0
        self.history: list[dict[str, Any]] = []

        # Resume if specified
        if self.config.resume_checkpoint_path is not None:
            self.resume_from_checkpoint(self.config.resume_checkpoint_path)

    def attach_samplers(
        self,
        neg_sampler: Any | None = None,
        neighbor_sampler: Any | None = None,
    ) -> None:
        """Attach sampler instances for v1.4 checkpoint RNG save/restore."""
        if neg_sampler is not None:
            self.neg_sampler = neg_sampler
            if self._pending_neg_sampler_rng_state is not None:
                self._restore_sampler_state(self.neg_sampler, self._pending_neg_sampler_rng_state)
                self._pending_neg_sampler_rng_state = None
        if neighbor_sampler is not None:
            self.neighbor_sampler = neighbor_sampler
            if self._pending_neighbor_sampler_rng_state is not None:
                self._restore_sampler_state(
                    self.neighbor_sampler, self._pending_neighbor_sampler_rng_state
                )
                self._pending_neighbor_sampler_rng_state = None

    def _prepare_samplers_for_epoch(self, epoch: int) -> None:
        """Bind epoch index on attached samplers before stream generation starts."""
        if self.neighbor_sampler is not None:
            target = getattr(self.neighbor_sampler, "sampler", self.neighbor_sampler)
            if hasattr(target, "begin_epoch"):
                target.begin_epoch(epoch)

    @staticmethod
    def _extract_sampler_state(sampler_obj: Any) -> Any | None:
        if sampler_obj is None:
            return None
        if hasattr(sampler_obj, "get_rng_state"):
            return sampler_obj.get_rng_state()
        inner = getattr(sampler_obj, "sampler", None)
        if inner is not None and hasattr(inner, "get_rng_state"):
            return inner.get_rng_state()
        return None

    @staticmethod
    def _restore_sampler_state(sampler_obj: Any, state: Any) -> None:
        if sampler_obj is None or state is None:
            return
        if hasattr(sampler_obj, "set_rng_state"):
            sampler_obj.set_rng_state(state)
            return
        inner = getattr(sampler_obj, "sampler", None)
        if inner is not None and hasattr(inner, "set_rng_state"):
            inner.set_rng_state(state)

    def _create_model(self) -> BaseHeteroGNN:
        """Instantiate GNN encoder based on model_type."""
        m_type = self.config.model_type.lower()
        if m_type == "graphsage":
            return HeteroGraphSAGE(
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
                user_feat_dim=self.config.user_feat_dim,
                host_feat_dim=self.config.host_feat_dim,
                edge_attr_dim=self.config.edge_attr_dim,
                edge_embed_dim=self.config.edge_embed_dim,
                dropout=self.config.dropout,
                transform_edge_attr=True,
                edge_standardizer=self.edge_standardizer,
            )
        elif m_type == "gat":
            return HeteroGAT(
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
                heads=self.config.heads,
                head_dim=self.config.head_dim,
                user_feat_dim=self.config.user_feat_dim,
                host_feat_dim=self.config.host_feat_dim,
                edge_attr_dim=self.config.edge_attr_dim,
                edge_embed_dim=self.config.edge_embed_dim,
                dropout=self.config.dropout,
                negative_slope=self.config.negative_slope,
                transform_edge_attr=True,
                edge_standardizer=self.edge_standardizer,
            )
        else:
            raise ValueError(f"Unsupported model_type: {self.config.model_type}")

    def train_batch(
        self,
        batch: TemporalTrainingBatch,
        is_final_in_epoch: bool = False,
    ) -> tuple[float, bool]:
        """Execute forward pass, contrastive ranking loss, and backward accumulation on a batch.

        Args:
            batch: TemporalTrainingBatch aligned for GNN message passing.
            is_final_in_epoch: Whether this is the final batch of the current epoch.

        Returns:
            Tuple of (loss_value, optimizer_stepped_flag).
        """
        if batch.batch_size == 0:
            return 0.0, False

        self.model.train()
        self.scoring_head.train()

        batch = batch.to(self.device)
        autocast_ctx = (
            torch.amp.autocast("cuda") if self.use_amp else contextlib.nullcontext()
        )

        with autocast_ctx:
            # 1. Inductive tripartite embedding extraction under Decision A10
            pos_emb, neg_emb = extract_batch_node_embeddings(self.model, batch)

            # 2. Score observed positive authentication events S(pos)
            s_pos = self.scoring_head(pos_emb[0], pos_emb[1], pos_emb[2])  # (B, 1)

            # 3. Score sampled-unobserved candidate events S(neg)
            b = batch.batch_size
            k = batch.num_negatives
            dim = self.model.hidden_dim

            if k == 1:
                s_neg = self.scoring_head(neg_emb[0], neg_emb[1], neg_emb[2])  # (B, 1)
            else:
                flat_u = neg_emb[0].view(b * k, dim)
                flat_s = neg_emb[1].view(b * k, dim)
                flat_d = neg_emb[2].view(b * k, dim)
                s_neg = self.scoring_head(flat_u, flat_s, flat_d).view(b, k)

            # 4. Compute contrastive margin ranking loss
            loss = self.loss_fn(s_pos, s_neg)

            # Finite loss check
            if not torch.isfinite(loss):
                raise ValueError(
                    f"Non-finite loss ({loss.item()}) detected at step {self.global_step}."
                )

            # Scale loss for gradient accumulation
            accum_steps = self.opt_manager.accum_steps
            scaled_loss = loss / accum_steps

        # 5. Backward pass with optional AMP scaling
        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self.global_step += 1

        # 6. Accumulation step with final partial accumulation handling
        optimizer_stepped = False
        if self.scaler is not None:
            self.opt_manager.current_accum_count += 1
            should_step = (
                self.opt_manager.current_accum_count >= accum_steps
            ) or (is_final_in_epoch and self.opt_manager.current_accum_count > 0)

            if should_step:
                optimizer_stepped = self._flush_accumulation()
        else:
            optimizer_stepped = self.opt_manager.step_accumulation(
                is_final_batch_in_epoch=is_final_in_epoch
            )

        # 7. Periodic VRAM check and cache empty
        if self.global_step % self.config.empty_cache_frequency == 0:
            self.resources.check_memory_safety()
            self.resources.empty_cache()

        return float(loss.item()), optimizer_stepped

    def _flush_accumulation(self) -> bool:
        """Flush any pending gradient accumulation window at epoch completion.

        Under AMP, applies partial window rescaling if pending count < accum_steps,
        unscales gradients, clips gradients, steps GradScaler and scheduler,
        zeroes gradients, and resets current_accum_count to 0.
        Under standard precision, delegates to OptimizerManager.flush_accumulation().

        Returns:
            True if an optimizer step was successfully executed,
            False if no accumulation was pending.
        """
        if self.opt_manager.current_accum_count == 0:
            return False

        if self.scaler is not None and self.scaler.is_enabled():
            accum_steps = self.opt_manager.accum_steps
            if self.opt_manager.current_accum_count < accum_steps:
                scale_f = float(accum_steps) / float(self.opt_manager.current_accum_count)
                for p in self.opt_manager.parameters:
                    if p.grad is not None:
                        p.grad.mul_(scale_f)

            self.scaler.unscale_(self.opt_manager.optimizer)
            per_opt = getattr(self.scaler, "_per_optimizer_states", {}).get(
                id(self.opt_manager.optimizer)
            )
            found_inf_map = (
                per_opt.get("found_inf_per_device") if isinstance(per_opt, dict) else None
            )
            found_inf = bool(
                found_inf_map
                and any(float(v.item()) > 0.0 for v in found_inf_map.values())
            )
            if not found_inf:
                self.opt_manager.clip_gradients()

            scale_before = float(self.scaler.get_scale())
            self.scaler.step(self.opt_manager.optimizer)
            self.scaler.update()
            scale_after = float(self.scaler.get_scale())

            optimizer_stepped = (
                (not found_inf)
                if found_inf_map is not None and len(found_inf_map) > 0
                else (scale_after >= scale_before)
            )

            if optimizer_stepped:
                self.opt_manager.total_optimizer_steps += 1
                if (
                    self.opt_manager.scheduler is not None
                    and self.config.scheduler_type.lower() in ("cosine", "linear")
                ):
                    self.opt_manager.scheduler.step()

            self.opt_manager.zero_grad()
            self.opt_manager.current_accum_count = 0
            return optimizer_stepped
        else:
            return self.opt_manager.flush_accumulation()

    def train_epoch(
        self,
        epoch: int,
        batch_source: Iterable[TemporalTrainingBatch],
    ) -> float:
        """Execute a complete training epoch over streamed batches.

        Args:
            epoch: Current epoch index.
            batch_source: Stream of TemporalTrainingBatch instances.

        Returns:
            Mean training loss across batches.
        """
        self.current_epoch = epoch
        self.opt_manager.on_epoch_start(epoch)
        self._prepare_samplers_for_epoch(epoch)
        total_loss = 0.0
        batch_count = 0
        t0 = time.perf_counter()

        # Materialize or stream batches
        batches = list(batch_source) if isinstance(batch_source, list) else None
        num_batches = len(batches) if batches is not None else None

        iterator = batches if batches is not None else batch_source

        for i, batch in enumerate(iterator):
            is_final = (num_batches is not None and i == num_batches - 1)
            t_step_start = time.perf_counter()

            try:
                loss_val, stepped = self.train_batch(batch, is_final_in_epoch=is_final)
            except torch.cuda.OutOfMemoryError as e:
                self.logger.log_error(f"Out of Memory error at step {self.global_step}: {e}")
                self.resources.empty_cache()
                raise e

            total_loss += loss_val
            batch_count += 1
            step_ms = (time.perf_counter() - t_step_start) * 1000.0

            # Record step in JSONL
            self.logger.log_train_step(
                epoch=epoch,
                step=self.global_step,
                loss=loss_val,
                lr=self.opt_manager.current_lr,
                batch_size=batch.batch_size,
                step_time_ms=step_ms,
            )

        # Flush any trailing partial accumulation window (e.g. from streaming generators)
        self._flush_accumulation()

        # Update epoch-level / adaptive segment-reanchored schedulers
        self.opt_manager.on_epoch_end(epoch)

        mean_loss = total_loss / batch_count if batch_count > 0 else 0.0
        epoch_duration = time.perf_counter() - t0
        self.logger.log_info(
            f"Epoch {epoch:02d} Complete | Mean Loss: {mean_loss:.4f} | "
            f"Batches: {batch_count} | Duration: {epoch_duration:.2f}s | "
            f"{self.resources.format_summary()}"
        )
        return mean_loss

    def validate(
        self,
        epoch: int,
        val_batches: Iterable[TemporalTrainingBatch],
        val_ground_truth_keys: set[tuple[int, str, str, str]] | None = None,
    ) -> ValidationResult:
        """Run validation evaluation without gradient updates.

        Args:
            epoch: Current epoch index.
            val_batches: Stream of validation batches.
            val_ground_truth_keys: Optional set of unique Red Team validation keys.

        Returns:
            ValidationResult.
        """
        val_res = self.validator.evaluate_validation(
            epoch=epoch,
            model=self.model,
            scoring_head=self.scoring_head,
            batches=val_batches,
            loss_fn=self.loss_fn,
            val_ground_truth_keys=val_ground_truth_keys,
            device=self.device,
        )
        self.logger.log_validation_results(epoch=epoch, metrics=val_res.to_dict())
        return val_res

    def create_checkpoint(
        self,
        epoch: int,
        best_metric_val: float,
        best_metric_name: str,
        best_epoch: int | None = None,
        patience_counter: int | None = None,
    ) -> GNNCheckpoint:
        """Create a GNNCheckpoint instance representing current training state."""
        std_prov = (
            getattr(self.edge_standardizer, "provenance_metadata", None)
            or getattr(self.edge_standardizer, "fit_provenance", None)
            if self.edge_standardizer is not None
            else None
        )
        scaler_state = self.scaler.state_dict() if self.scaler is not None else None
        b_epoch = best_epoch if best_epoch is not None else self.best_epoch
        p_counter = (
            patience_counter if patience_counter is not None else self.patience_counter
        )
        return GNNCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            model_architecture=self.config.model_type.lower(),
            model_state_dict=self.model.state_dict(),
            scoring_head_state_dict=self.scoring_head.state_dict(),
            optimizer_state_dict=self.opt_manager.state_dict(),
            scheduler_state_dict=(
                self.opt_manager.scheduler.state_dict()
                if self.opt_manager.scheduler is not None
                else None
            ),
            epoch=epoch,
            global_step=self.global_step,
            best_metric_value=best_metric_val,
            best_metric_name=best_metric_name,
            config=self.config.to_dict(),
            rng_states=capture_rng_state(),
            standardizer_provenance=std_prov,
            dataset_split_identity="D4_TRAIN",
            scaler_state_dict=scaler_state,
            best_epoch=b_epoch,
            patience_counter=p_counter,
            neg_sampler_rng_state=self._extract_sampler_state(self.neg_sampler),
            neighbor_sampler_rng_state=self._extract_sampler_state(self.neighbor_sampler),
        )

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Resume training state from a saved checkpoint."""
        ckpt = self.checkpoints.load(checkpoint_path, map_location=self.device)
        self.checkpoints.verify_compatibility(ckpt, self.config)

        self.model.load_state_dict(ckpt.model_state_dict)
        self.scoring_head.load_state_dict(ckpt.scoring_head_state_dict)

        opt_state = dict(ckpt.optimizer_state_dict)
        if "scheduler" not in opt_state:
            opt_state["scheduler"] = ckpt.scheduler_state_dict
        self.opt_manager.load_state_dict(opt_state)

        if (
            hasattr(ckpt, "scaler_state_dict")
            and ckpt.scaler_state_dict is not None
            and self.scaler is not None
        ):
            self.scaler.load_state_dict(ckpt.scaler_state_dict)

        self.current_epoch = ckpt.epoch
        self.opt_manager.on_resume(
            current_epoch=self.current_epoch,
            num_epochs=self.config.num_epochs,
        )
        self.global_step = ckpt.global_step
        self.best_metric_value = ckpt.best_metric_value
        self.best_epoch = getattr(ckpt, "best_epoch", ckpt.epoch)
        self.patience_counter = getattr(ckpt, "patience_counter", 0)

        # Restore RNG states after checkpoint loading operations, before next stochastic operation
        if ckpt.rng_states:
            restore_rng_state(ckpt.rng_states)

        neg_rng = getattr(ckpt, "neg_sampler_rng_state", None)
        if neg_rng is not None:
            if self.neg_sampler is not None:
                self._restore_sampler_state(self.neg_sampler, neg_rng)
            else:
                self._pending_neg_sampler_rng_state = neg_rng

        neigh_rng = getattr(ckpt, "neighbor_sampler_rng_state", None)
        if neigh_rng is not None:
            if self.neighbor_sampler is not None:
                self._restore_sampler_state(self.neighbor_sampler, neigh_rng)
            else:
                self._pending_neighbor_sampler_rng_state = neigh_rng

        if ckpt.schema_version != CHECKPOINT_SCHEMA_VERSION:
            self.logger.log_info(
                f"Legacy checkpoint schema compatibility mode: loaded v{ckpt.schema_version} "
                f"(active schema v{CHECKPOINT_SCHEMA_VERSION}); missing v1.4 RNG metadata "
                "defaulted without silent reinterpretation."
            )

        self.logger.log_info(
            f"Resumed training from {checkpoint_path} "
            f"at epoch {ckpt.epoch}, step {ckpt.global_step}."
        )

    def fit(
        self,
        train_batch_generator_fn: Any,
        val_batch_generator_fn: Any | None = None,
        val_ground_truth_keys: set[tuple[int, str, str, str]] | None = None,
        streaming_val_fn: Any | None = None,
        stop_after_epoch: int | None = None,
    ) -> TrainingRunResult:
        """Execute complete multi-epoch training and validation run with early stopping.

        Args:
            train_batch_generator_fn: Callable returning iterable of training batches for an epoch.
            val_batch_generator_fn: Optional callable returning iterable of validation batches.
            val_ground_truth_keys: Optional set of unique Red Team validation keys.
            streaming_val_fn: Optional callable `(epoch) -> ValidationResult` for streaming eval.
            stop_after_epoch: Optional inclusive epoch ceiling to stop cleanly after full
                validation and checkpointing while keeping `config.num_epochs` & LR intact.

        Returns:
            TrainingRunResult.
        """
        if stop_after_epoch is not None and int(stop_after_epoch) < 1:
            raise ValueError(f"stop_after_epoch must be >= 1, got {stop_after_epoch}")
        t_run_start = time.perf_counter()
        self.logger.log_info(
            f"Starting training run: Architecture={self.config.model_type.upper()}, "
            f"Epochs={self.config.num_epochs}, BatchSize={self.config.batch_size}, "
            f"Device={self.device}, AMP={self.use_amp}, "
            f"SchedulerTotalSteps={self.resolved_total_steps}"
        )

        start_epoch = self.current_epoch + 1
        effective_last_epoch = (
            min(self.config.num_epochs, int(stop_after_epoch))
            if stop_after_epoch is not None
            else self.config.num_epochs
        )
        if start_epoch > effective_last_epoch:
            self.logger.log_info(
                f"Training already completed {self.current_epoch} epochs >= target "
                f"{effective_last_epoch} epochs. Returning without additional training."
            )
            latest_candidate = self.checkpoints.checkpoint_dir / "checkpoint_latest.pt"
            best_candidate = self.checkpoints.checkpoint_dir / "checkpoint_best.pt"
            return TrainingRunResult(
                model_architecture=self.config.model_type.lower(),
                total_epochs_trained=self.current_epoch,
                total_optimizer_steps=self.opt_manager.total_optimizer_steps,
                best_epoch=self.best_epoch,
                best_metric_name=self.config.primary_metric,
                best_metric_value=self.best_metric_value,
                final_train_loss=0.0,
                stopped_early=False,
                latest_checkpoint_path=latest_candidate if latest_candidate.exists() else None,
                best_checkpoint_path=best_candidate if best_candidate.exists() else None,
                training_duration_seconds=round(time.perf_counter() - t_run_start, 2),
                history=list(self.history),
            )

        patience_counter = self.patience_counter
        stopped_early = False
        latest_candidate = self.checkpoints.checkpoint_dir / "checkpoint_latest.pt"
        best_candidate = self.checkpoints.checkpoint_dir / "checkpoint_best.pt"
        latest_path: Path | None = latest_candidate if latest_candidate.exists() else None
        best_path: Path | None = best_candidate if best_candidate.exists() else None
        last_train_loss = 0.0

        for epoch in range(start_epoch, effective_last_epoch + 1):
            self._prepare_samplers_for_epoch(epoch)
            train_batches = train_batch_generator_fn(epoch)
            last_train_loss = self.train_epoch(epoch, train_batches)

            # Evaluate on validation partition if validator provided
            current_metric = None
            if (
                (streaming_val_fn is not None or val_batch_generator_fn is not None)
                and epoch % self.config.eval_every_epochs == 0
            ):
                if streaming_val_fn is not None:
                    val_res = streaming_val_fn(epoch)
                    self.logger.log_validation_results(epoch=epoch, metrics=val_res.to_dict())
                else:
                    val_batches = val_batch_generator_fn()
                    val_res = self.validate(
                        epoch=epoch,
                        val_batches=val_batches,
                        val_ground_truth_keys=val_ground_truth_keys,
                    )

                # Determine metric for model selection
                if self.config.primary_metric == "val_loss":
                    current_metric = val_res.val_loss
                else:
                    current_metric = getattr(val_res, self.config.primary_metric, None)
                    if current_metric is None and val_res.val_loss is not None:
                        current_metric = (
                            -val_res.val_loss
                            if self.config.metric_mode == "max"
                            else val_res.val_loss
                        )
            else:
                # If no validation generator, default to training loss
                current_metric = (
                    -last_train_loss
                    if self.config.metric_mode == "max"
                    else last_train_loss
                )

            if current_metric is None:
                current_metric = (
                    -last_train_loss
                    if self.config.metric_mode == "max"
                    else last_train_loss
                )

            # Check if this is the best epoch
            is_better = False
            if current_metric is not None:
                if self.config.metric_mode == "max":
                    is_better = (current_metric - self.best_metric_value) > self.config.min_delta
                else:
                    is_better = (self.best_metric_value - current_metric) > self.config.min_delta

            if is_better:
                self.best_metric_value = current_metric
                self.best_epoch = epoch
                patience_counter = 0
                is_best = True
            else:
                patience_counter += 1
                is_best = False

            self.patience_counter = patience_counter

            # Save checkpoints
            ckpt = self.create_checkpoint(
                epoch=epoch,
                best_metric_val=self.best_metric_value,
                best_metric_name=self.config.primary_metric,
                best_epoch=self.best_epoch,
                patience_counter=self.patience_counter,
            )
            if self.config.save_latest:
                latest_path = self.checkpoints.save(ckpt, filename="checkpoint_latest.pt")
            if is_best and self.config.save_best:
                best_path = self.checkpoints.save(
                    ckpt, filename="checkpoint_best.pt", is_best=True
                )
                self.logger.log_info(
                    f"New best model saved at epoch {epoch} with "
                    f"{self.config.primary_metric}={current_metric:.4f}"
                )

            # Early stopping check
            if patience_counter >= self.config.patience:
                self.logger.log_info(
                    f"Early stopping triggered: no improvement for {patience_counter} epochs."
                )
                stopped_early = True
                break

            if stop_after_epoch is not None and epoch >= int(stop_after_epoch):
                self.logger.log_info(
                    f"Clean bounded stop after epoch {epoch} "
                    f"(stop_after_epoch={stop_after_epoch}; configured horizon "
                    f"num_epochs={self.config.num_epochs} preserved for resume)."
                )
                break

        total_duration = time.perf_counter() - t_run_start
        self.logger.log_info(
            f"Training run finished in {total_duration:.2f}s. "
            f"Best Epoch: {self.best_epoch} "
            f"({self.config.primary_metric}={self.best_metric_value:.4f})"
        )

        return TrainingRunResult(
            model_architecture=self.config.model_type.lower(),
            total_epochs_trained=self.current_epoch,
            total_optimizer_steps=self.opt_manager.total_optimizer_steps,
            best_epoch=self.best_epoch,
            best_metric_name=self.config.primary_metric,
            best_metric_value=self.best_metric_value,
            final_train_loss=last_train_loss,
            stopped_early=stopped_early,
            latest_checkpoint_path=latest_path,
            best_checkpoint_path=best_path,
            training_duration_seconds=round(total_duration, 2),
            history=list(self.history),
        )
