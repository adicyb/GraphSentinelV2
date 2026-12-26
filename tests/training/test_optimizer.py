"""Unit tests for optimizer, scheduler, and gradient accumulation management."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.optimizer import OptimizerManager


class SimpleModel(nn.Module):
    """Simple linear module for testing optimizer dynamics."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 1, bias=False)
        nn.init.constant_(self.fc.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_optimizer_manager_initialization() -> None:
    """OptimizerManager correctly configures AdamW and scheduler."""
    model = SimpleModel()
    cfg = TrainingConfig(optimizer_type="AdamW", learning_rate=0.01, scheduler_type="cosine")
    mgr = OptimizerManager([model], config=cfg, total_steps=100)

    assert mgr.current_lr == 0.01
    assert mgr.accum_steps == 4
    assert mgr.current_accum_count == 0
    assert mgr.total_optimizer_steps == 0


def test_gradient_accumulation_and_stepping() -> None:
    """OptimizerManager accumulates gradients and steps every accum_steps batches."""
    model = SimpleModel()
    cfg = TrainingConfig(
        optimizer_type="AdamW",
        learning_rate=0.1,
        gradient_accumulation_steps=3,
        scheduler_type="none",
    )
    mgr = OptimizerManager([model], config=cfg)

    x = torch.ones((1, 4))

    # Batch 1
    loss1 = model(x).sum() / 3.0
    loss1.backward()
    stepped1 = mgr.step_accumulation(is_final_batch_in_epoch=False)
    assert not stepped1
    assert mgr.current_accum_count == 1
    assert mgr.total_optimizer_steps == 0

    # Batch 2
    loss2 = model(x).sum() / 3.0
    loss2.backward()
    stepped2 = mgr.step_accumulation(is_final_batch_in_epoch=False)
    assert not stepped2
    assert mgr.current_accum_count == 2
    assert mgr.total_optimizer_steps == 0

    # Batch 3 -> triggers step
    loss3 = model(x).sum() / 3.0
    loss3.backward()
    stepped3 = mgr.step_accumulation(is_final_batch_in_epoch=False)
    assert stepped3
    assert mgr.current_accum_count == 0
    assert mgr.total_optimizer_steps == 1


def test_final_partial_gradient_accumulation() -> None:
    """Final batch with partial accumulation steps immediately and rescales gradients."""
    model = SimpleModel()
    cfg = TrainingConfig(
        optimizer_type="AdamW",
        learning_rate=0.1,
        gradient_accumulation_steps=4,
        scheduler_type="none",
    )
    mgr = OptimizerManager([model], config=cfg)

    x = torch.ones((1, 4))

    # Accumulate 2 batches out of 4
    loss1 = model(x).sum() / 4.0
    loss1.backward()
    mgr.step_accumulation(is_final_batch_in_epoch=False)

    loss2 = model(x).sum() / 4.0
    loss2.backward()

    # Step with final batch flag True
    stepped = mgr.step_accumulation(is_final_batch_in_epoch=True)
    assert stepped
    assert mgr.current_accum_count == 0
    assert mgr.total_optimizer_steps == 1


def test_finite_gradient_check() -> None:
    """Non-finite gradients trigger explicit ValueError."""
    model = SimpleModel()
    cfg = TrainingConfig()
    mgr = OptimizerManager([model], config=cfg)

    # Inject NaN into gradient
    model.fc.weight.grad = torch.tensor([[float("nan"), 1.0, 1.0, 1.0]])

    with pytest.raises(ValueError, match="Non-finite gradient"):
        mgr.check_finite_gradients()


def test_gradient_clipping() -> None:
    """Gradients exceeding max_grad_norm are clipped."""
    model = SimpleModel()
    cfg = TrainingConfig(max_grad_norm=0.5)
    mgr = OptimizerManager([model], config=cfg)

    model.fc.weight.grad = torch.tensor([[10.0, 10.0, 10.0, 10.0]])
    norm = mgr.clip_gradients()
    assert norm == 20.0  # sqrt(4 * 100) = 20
    clipped_norm = torch.norm(model.fc.weight.grad).item()
    assert abs(clipped_norm - 0.5) < 1e-4
