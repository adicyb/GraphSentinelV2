"""Unit tests for training configuration schema and validation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from graphsentinel.training.config import TrainingConfig
from graphsentinel.utils.chronological import TRAIN_END_TIME


def test_config_default_initialization() -> None:
    """Default TrainingConfig satisfies all structural and methodological invariants."""
    cfg = TrainingConfig()
    assert cfg.model_type == "graphsage"
    assert cfg.hidden_dim == 64
    assert cfg.num_layers == 2
    assert cfg.optimizer_type == "AdamW"
    assert cfg.learning_rate == 0.001
    assert cfg.weight_decay == 0.0001
    assert cfg.batch_size == 128
    assert cfg.num_negatives == 5
    assert cfg.margin == 1.0
    assert cfg.gradient_accumulation_steps == 4
    assert cfg.seed == 42
    assert cfg.dropout == 0.1
    assert cfg.train_end_time == TRAIN_END_TIME


def test_config_gat_head_dimension_validation() -> None:
    """GAT configuration enforces heads * head_dim == hidden_dim."""
    # Valid
    cfg = TrainingConfig(model_type="gat", hidden_dim=64, heads=4, head_dim=16)
    assert cfg.model_type == "gat"

    # Invalid dimension product
    with pytest.raises(ValueError, match="Multi-head dimension mismatch|GAT heads"):
        TrainingConfig(model_type="gat", hidden_dim=64, heads=4, head_dim=12)


def test_config_rejection_of_invalid_parameters() -> None:
    """Invalid parameter values trigger explicit ValueError exceptions."""
    with pytest.raises(ValueError, match="Unsupported model_type"):
        TrainingConfig(model_type="unsupported_model")

    with pytest.raises(ValueError, match="learning_rate must be positive"):
        TrainingConfig(learning_rate=-0.01)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        TrainingConfig(batch_size=0)

    with pytest.raises(ValueError, match="margin must be positive"):
        TrainingConfig(margin=0.0)

    with pytest.raises(ValueError, match="gradient_accumulation_steps must be positive"):
        TrainingConfig(gradient_accumulation_steps=0)

    with pytest.raises(ValueError, match="frozen D4 boundary"):
        TrainingConfig(train_end_time=500000)


def test_config_yaml_serialization_roundtrip() -> None:
    """TrainingConfig serializes to YAML and reloads with exact parameter equality."""
    cfg = TrainingConfig(
        model_type="gat",
        hidden_dim=32,
        heads=2,
        head_dim=16,
        learning_rate=0.0005,
        batch_size=64,
        num_negatives=3,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test_config.yaml"
        cfg.to_yaml(path)
        assert path.exists()

        reloaded = TrainingConfig.from_yaml(path)
        assert reloaded.model_type == "gat"
        assert reloaded.hidden_dim == 32
        assert reloaded.heads == 2
        assert reloaded.head_dim == 16
        assert reloaded.learning_rate == 0.0005
        assert reloaded.batch_size == 64
        assert reloaded.num_negatives == 3
        assert reloaded.to_dict() == cfg.to_dict()
