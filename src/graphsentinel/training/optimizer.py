"""Optimizer, scheduler, and gradient accumulation management for GraphSentinel training.

Implements Phase 4.4 optimizer lifecycle:
- AdamW (default), Adam, and SGD with configurable learning rate, weight decay, and betas.
- CosineAnnealingLR, StepLR, LinearLR, and None scheduler integrations.
- Finite-gradient safety checks (detecting NaN/Inf before step).
- Gradient clipping via torch.nn.utils.clip_grad_norm_.
- Exact gradient accumulation scaling and final partial accumulation handling.
- Safe zeroing via optimizer.zero_grad(set_to_none=True).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Iterable

import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import (
    LinearLR,
    LRScheduler,
    StepLR,
)

from graphsentinel.training.config import TrainingConfig

CLAMPED_SEGMENT_COSINE_IMPL: str = "clamped_segment_cosine_v1"


class ClampedSegmentCosineLR(LRScheduler):
    """Clamped, epoch-reanchored cosine annealing scheduler for variable subbatch streams.

    Properties:
    1. Normalized progress p = min(1.0, (step - seg_start) / T_seg) is clamped to [0, 1].
    2. Once p reaches 1.0 (or LR reaches eta_min), LR permanently locks at eta_min (no rebound).
    3. At each completed epoch boundary (before the final epoch), T_rem is estimated from
       mean observed actual optimizer updates across completed epochs and the cosine segment
       is re-anchored from the achieved current LR (preserving exact C0 continuity).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        num_epochs: int = 1,
        eta_min: float = 0.0,
        adaptive_reanchor: bool = True,
        last_epoch: int = -1,
    ) -> None:
        self.T_max: int = max(1, int(total_steps))
        self.initial_total_steps: int = self.T_max
        self.num_epochs: int = max(1, int(num_epochs))
        self.eta_min: float = float(eta_min)
        self.adaptive_reanchor: bool = bool(adaptive_reanchor)

        self.cumulative_opt_steps: int = 0
        self.current_epoch: int = 0
        self.completed_epochs: int = 0
        self.steps_per_completed_epoch: list[int] = []
        self.current_epoch_opt_steps: int = 0

        self.segment_start_step: int = 0
        self.segment_total_steps: int = self.T_max
        self.segment_end_step: int = self.T_max
        self.adaptive_horizon_steps: int = self.T_max

        init_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.segment_start_lrs: list[float] = list(init_lrs)
        self.current_lrs: list[float] = list(init_lrs)
        self.locked_at_eta_min: bool = all(lr <= self.eta_min for lr in init_lrs)

        super().__init__(optimizer, last_epoch=last_epoch)
        self.current_lrs = [float(x) for x in self._last_lr]

    def get_lr(self) -> list[float]:
        """Compute current learning rates clamped within [eta_min, segment_start_lr]."""
        step_now = max(0, int(self.last_epoch))
        if self.locked_at_eta_min:
            return [min(self.eta_min, float(b_lr)) for b_lr in self.segment_start_lrs]

        seg_steps = max(0, step_now - self.segment_start_step)
        denom = max(1, self.segment_total_steps)
        progress = min(1.0, float(seg_steps) / float(denom))

        if progress >= 1.0:
            self.locked_at_eta_min = True
            return [min(self.eta_min, float(s_lr)) for s_lr in self.segment_start_lrs]

        cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        lrs: list[float] = []
        for s_lr in self.segment_start_lrs:
            start_v = float(s_lr)
            floor_v = min(self.eta_min, start_v)
            lr_val = floor_v + (start_v - floor_v) * cos_decay
            lrs.append(max(floor_v, lr_val))

        if (
            step_now > self.segment_start_step
            and all(
                lr <= min(self.eta_min, float(s_lr)) + 1e-18
                for lr, s_lr in zip(lrs, self.segment_start_lrs, strict=True)
            )
        ):
            self.locked_at_eta_min = True
        return lrs

    def step(self, epoch: int | None = None) -> None:
        """Advance scheduler by one actual optimizer update (ignoring __init__ _initial_step)."""
        super().step(epoch)
        if int(self.last_epoch) > 0:
            self.cumulative_opt_steps = int(self.last_epoch)
            self.current_epoch_opt_steps += 1
        self.current_lrs = [float(x) for x in self._last_lr]

    def on_epoch_start(self, epoch: int) -> None:
        """Mark entry into an epoch without resetting mid-epoch resumed counts."""
        ep_i = int(epoch)
        if self.current_epoch != ep_i:
            self.current_epoch = ep_i
            self.current_epoch_opt_steps = 0

    def _estimate_remaining_horizon(self, remaining_epochs: int) -> int:
        """Estimate remaining optimizer steps strictly from completed observed epochs."""
        total_obs = sum(self.steps_per_completed_epoch)
        n_obs = len(self.steps_per_completed_epoch)
        if n_obs > 0 and total_obs > 0:
            avg_per_epoch = float(total_obs) / float(n_obs)
            return max(1, round(avg_per_epoch * float(remaining_epochs)))
        return max(1, self.initial_total_steps - self.cumulative_opt_steps)

    def _reanchor_segment(self, remaining_steps: int) -> None:
        """Re-anchor cosine decay continuously from current achieved LR."""
        self.segment_start_step = int(self.cumulative_opt_steps)
        self.segment_total_steps = max(1, int(remaining_steps))
        self.segment_end_step = self.segment_start_step + self.segment_total_steps
        self.adaptive_horizon_steps = self.segment_end_step
        self.segment_start_lrs = list(self.current_lrs)

        floor_reached = all(
            cur <= min(self.eta_min, float(b_lr)) + 1e-18
            for cur, b_lr in zip(self.current_lrs, self.base_lrs, strict=True)
        )
        if floor_reached:
            self.locked_at_eta_min = True

    def on_epoch_end(self, epoch: int) -> None:
        """Record observed epoch optimizer updates and re-anchor remaining horizon cleanly."""
        ep_i = int(epoch)
        self.current_epoch = ep_i
        if len(self.steps_per_completed_epoch) < ep_i:
            self.steps_per_completed_epoch.append(int(self.current_epoch_opt_steps))
            self.completed_epochs = len(self.steps_per_completed_epoch)
        self.current_epoch_opt_steps = 0

        if not self.adaptive_reanchor or self.locked_at_eta_min:
            return

        remaining_epochs = max(0, self.num_epochs - self.completed_epochs)
        if remaining_epochs > 0:
            t_rem = self._estimate_remaining_horizon(remaining_epochs)
            self._reanchor_segment(t_rem)
        elif self.cumulative_opt_steps >= self.segment_end_step:
            self.locked_at_eta_min = True

    def on_resume(self, current_epoch: int, num_epochs: int) -> None:
        """Adjust remaining horizon only if target num_epochs changed upon checkpoint resume."""
        new_num_epochs = max(1, int(num_epochs))
        if new_num_epochs == self.num_epochs:
            return

        self.num_epochs = new_num_epochs
        if not self.adaptive_reanchor or self.locked_at_eta_min:
            return

        # Re-calibrate from observed epochs when epoch budget expands/contracts on resume
        if int(current_epoch) == self.completed_epochs:
            rem_epochs = max(0, new_num_epochs - self.completed_epochs)
            if rem_epochs > 0:
                self._reanchor_segment(self._estimate_remaining_horizon(rem_epochs))
        else:
            total_obs = sum(self.steps_per_completed_epoch)
            n_obs = len(self.steps_per_completed_epoch)
            if n_obs > 0 and total_obs > 0:
                avg = float(total_obs) / float(n_obs)
                full_rem = max(0, new_num_epochs - int(current_epoch))
                in_ep_rem = max(0.0, avg - float(self.current_epoch_opt_steps))
                t_rem = max(1, round(in_ep_rem + avg * float(full_rem)))
                self._reanchor_segment(t_rem)

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler including full adaptive segment state inside v1.4 dict."""
        state = super().state_dict()
        state.update(
            {
                "scheduler_impl": CLAMPED_SEGMENT_COSINE_IMPL,
                "T_max": int(self.T_max),
                "initial_total_steps": int(self.initial_total_steps),
                "num_epochs": int(self.num_epochs),
                "eta_min": float(self.eta_min),
                "adaptive_reanchor": bool(self.adaptive_reanchor),
                "cumulative_opt_steps": int(self.cumulative_opt_steps),
                "current_epoch": int(self.current_epoch),
                "completed_epochs": int(self.completed_epochs),
                "steps_per_completed_epoch": list(self.steps_per_completed_epoch),
                "current_epoch_opt_steps": int(self.current_epoch_opt_steps),
                "segment_start_step": int(self.segment_start_step),
                "segment_end_step": int(self.segment_end_step),
                "segment_total_steps": int(self.segment_total_steps),
                "segment_start_lrs": [float(x) for x in self.segment_start_lrs],
                "adaptive_horizon_steps": int(self.adaptive_horizon_steps),
                "locked_at_eta_min": bool(self.locked_at_eta_min),
                "current_lrs": [float(x) for x in self.current_lrs],
            }
        )
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore ClampedSegmentCosineLR state strictly rejecting mismatched scheduler impls."""
        impl = state_dict.get("scheduler_impl")
        if impl != CLAMPED_SEGMENT_COSINE_IMPL:
            raise ValueError(
                f"Incompatible scheduler state implementation '{impl}': "
                f"expected '{CLAMPED_SEGMENT_COSINE_IMPL}'."
            )

        base_keys = {
            k: v
            for k, v in state_dict.items()
            if k
            in {
                "base_lrs",
                "last_epoch",
                "_step_count",
                "_last_lr",
                "_get_lr_called_within_step",
            }
        }
        super().load_state_dict(base_keys)

        self.T_max = int(state_dict["T_max"])
        self.initial_total_steps = int(state_dict["initial_total_steps"])
        self.num_epochs = int(state_dict["num_epochs"])
        self.eta_min = float(state_dict["eta_min"])
        self.adaptive_reanchor = bool(state_dict.get("adaptive_reanchor", True))
        self.cumulative_opt_steps = int(state_dict["cumulative_opt_steps"])
        self.current_epoch = int(state_dict["current_epoch"])
        self.completed_epochs = int(state_dict["completed_epochs"])
        self.steps_per_completed_epoch = [int(x) for x in state_dict["steps_per_completed_epoch"]]
        self.current_epoch_opt_steps = int(state_dict["current_epoch_opt_steps"])
        self.segment_start_step = int(state_dict["segment_start_step"])
        self.segment_end_step = int(state_dict["segment_end_step"])
        self.segment_total_steps = int(state_dict["segment_total_steps"])
        self.segment_start_lrs = [float(x) for x in state_dict["segment_start_lrs"]]
        self.adaptive_horizon_steps = int(state_dict["adaptive_horizon_steps"])
        self.locked_at_eta_min = bool(state_dict["locked_at_eta_min"])
        self.current_lrs = [float(x) for x in state_dict["current_lrs"]]
        self._last_lr = list(self.current_lrs)
        for group, lr_val in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            group["lr"] = lr_val


class OptimizerManager:
    """Manages optimizer updates, gradient accumulation, clipping, and scheduling."""

    def __init__(
        self,
        modules: Iterable[nn.Module],
        config: TrainingConfig,
        total_steps: int | None = None,
    ) -> None:
        """Initialize optimizer and learning rate scheduler for provided modules.

        Args:
            modules: Sequence of PyTorch modules whose parameters will be optimized
                     (e.g., GNN encoder and TripartiteEventScoringHead).
            config: Validated TrainingConfig containing optimizer and scheduler parameters.
            total_steps: Total anticipated training steps across all epochs.
        """
        self.config = config
        self.modules = list(modules)

        # Collect trainable parameters from all modules
        all_params = [
            p
            for p in itertools.chain.from_iterable(m.parameters() for m in self.modules)
            if p.requires_grad
        ]
        if not all_params:
            raise ValueError("No trainable parameters found in provided modules.")
        self.parameters = all_params

        # 1. Instantiate Optimizer
        opt_type = self.config.optimizer_type.lower()
        if opt_type == "adamw":
            self.optimizer: Optimizer = AdamW(
                self.parameters,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                eps=self.config.eps,
                betas=self.config.betas,
            )
        elif opt_type == "adam":
            self.optimizer = Adam(
                self.parameters,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                eps=self.config.eps,
                betas=self.config.betas,
            )
        elif opt_type == "sgd":
            self.optimizer = SGD(
                self.parameters,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=self.config.momentum,
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {self.config.optimizer_type}")

        # 2. Instantiate Scheduler
        sched_type = self.config.scheduler_type.lower()
        self.scheduler: LRScheduler | None = None

        if sched_type == "cosine":
            has_horizon = total_steps is not None and total_steps > 0
            t_max = total_steps if has_horizon else 1000
            self.scheduler = ClampedSegmentCosineLR(
                self.optimizer,
                total_steps=t_max,
                num_epochs=self.config.num_epochs,
                eta_min=self.config.min_lr,
                adaptive_reanchor=has_horizon,
            )
        elif sched_type == "step":
            self.scheduler = StepLR(
                self.optimizer,
                step_size=self.config.step_size,
                gamma=self.config.gamma,
            )
        elif sched_type == "linear":
            total_s = total_steps if total_steps is not None and total_steps > 0 else 1000
            self.scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config.min_lr / self.config.learning_rate,
                total_iters=total_s,
            )
        elif sched_type in ("none", ""):
            self.scheduler = None
        else:
            raise ValueError(f"Unsupported scheduler type: {self.config.scheduler_type}")

        # Gradient accumulation state
        self.accum_steps = self.config.gradient_accumulation_steps
        self.current_accum_count: int = 0
        self.total_optimizer_steps: int = 0

    @property
    def current_lr(self) -> float:
        """Return the current learning rate from the first parameter group."""
        return float(self.optimizer.param_groups[0]["lr"])

    def zero_grad(self) -> None:
        """Zero gradients across all optimized parameters with set_to_none=True."""
        self.optimizer.zero_grad(set_to_none=True)

    def check_finite_gradients(self) -> None:
        """Verify that all computed parameter gradients are finite (no NaN or Inf).

        Raises:
            ValueError: If non-finite gradient is detected.
        """
        for i, p in enumerate(self.parameters):
            if p.grad is not None:
                if torch.isnan(p.grad).any():
                    raise ValueError(f"Non-finite gradient (NaN) detected in parameter #{i}")
                if torch.isinf(p.grad).any():
                    raise ValueError(f"Non-finite gradient (Inf) detected in parameter #{i}")

    def clip_gradients(self) -> float:
        """Clip gradients to max_grad_norm and return original total norm."""
        total_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters,
            max_norm=self.config.max_grad_norm,
        )
        return float(total_norm)

    def on_epoch_start(self, epoch: int) -> None:
        """Notify adaptive scheduler that an epoch is beginning."""
        if isinstance(self.scheduler, ClampedSegmentCosineLR):
            self.scheduler.on_epoch_start(epoch)

    def on_epoch_end(self, epoch: int) -> None:
        """Notify adaptive scheduler or step epoch-level scheduler upon epoch completion."""
        if isinstance(self.scheduler, ClampedSegmentCosineLR):
            self.scheduler.on_epoch_end(epoch)
        else:
            self.step_epoch_scheduler()

    def on_resume(self, current_epoch: int, num_epochs: int) -> None:
        """Notify adaptive scheduler upon checkpoint resume."""
        if isinstance(self.scheduler, ClampedSegmentCosineLR):
            self.scheduler.on_resume(current_epoch=current_epoch, num_epochs=num_epochs)

    def flush_accumulation(self) -> bool:
        """Flush any pending gradient accumulation window at epoch completion.

        If current_accum_count > 0, rescales gradients by (accum_steps / current_accum_count)
        when partially accumulated, checks finite gradients, clips gradients, steps optimizer
        and scheduler, zeroes gradients, and resets current_accum_count to 0.

        Returns:
            True if an optimizer step was executed, False if no accumulation was pending.
        """
        if self.current_accum_count == 0:
            return False

        # Correct partial accumulation: if stepped early with r < accum_steps,
        # rescale gradients to maintain the identical expectation
        if self.current_accum_count < self.accum_steps:
            scale_factor = float(self.accum_steps) / float(self.current_accum_count)
            for p in self.parameters:
                if p.grad is not None:
                    p.grad.mul_(scale_factor)

        # 1. Finite-gradient check
        self.check_finite_gradients()

        # 2. Gradient clipping
        self.clip_gradients()

        # 3. Optimizer step
        self.optimizer.step()
        self.total_optimizer_steps += 1

        # 4. Step scheduler if per-step scheduler
        if self.scheduler is not None and self.config.scheduler_type.lower() in (
            "cosine",
            "linear",
        ):
            self.scheduler.step()

        # 5. Reset accumulation counter and zero gradients
        self.zero_grad()
        self.current_accum_count = 0
        return True

    def step_accumulation(
        self,
        is_final_batch_in_epoch: bool = False,
    ) -> bool:
        """Handle gradient accumulation step, gradient check, clipping, and optimizer step.

        Args:
            is_final_batch_in_epoch: Whether this is the final batch in the epoch stream.
                                     If True and partial accumulation is pending, steps immediately.

        Returns:
            True if an optimizer step was executed, False if still accumulating.
        """
        self.current_accum_count += 1

        # Check whether an optimizer step should trigger
        should_step = (self.current_accum_count >= self.accum_steps) or (
            is_final_batch_in_epoch and self.current_accum_count > 0
        )

        if not should_step:
            return False

        return self.flush_accumulation()

    def step_epoch_scheduler(self) -> None:
        """Step epoch-level schedulers (e.g. StepLR)."""
        if self.scheduler is not None and self.config.scheduler_type.lower() == "step":
            self.scheduler.step()

    def state_dict(self) -> dict[str, Any]:
        """Serialize optimizer and scheduler state."""
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "current_accum_count": self.current_accum_count,
            "total_optimizer_steps": self.total_optimizer_steps,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer and scheduler state."""
        if "optimizer" in state_dict:
            self.optimizer.load_state_dict(state_dict["optimizer"])
        elif "param_groups" in state_dict:
            self.optimizer.load_state_dict(state_dict)
        if (
            "scheduler" in state_dict
            and self.scheduler is not None
            and state_dict["scheduler"] is not None
        ):
            self.scheduler.load_state_dict(state_dict["scheduler"])
        self.current_accum_count = state_dict.get("current_accum_count", 0)
        self.total_optimizer_steps = state_dict.get("total_optimizer_steps", 0)
