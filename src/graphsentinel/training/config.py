"""Training configuration schema and validation for GraphSentinel GNNs.

Implements Phase 4.4 configuration management under Decision A10 and Methodological Decision D4:
- Architecture-agnostic settings for HeteroGraphSAGE and HeteroGAT.
- Optimizer, scheduler, and gradient accumulation parameters.
- Margin ranking loss parameters (gamma=1.0 default).
- Memory, AMP, and resource safety thresholds for target hardware (RTX 3050 4 GB / 14 GB RAM).
- Checkpoint, logging, and evaluation protocol configurations.
- Full YAML serialization and deserialization with strict validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from graphsentinel.graph.schema import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
)
from graphsentinel.utils.chronological import (
    TRAIN_END_TIME,
    TRAIN_START_TIME,
    VAL_END_TIME,
    VAL_START_TIME,
)


@dataclass
class TrainingConfig:
    """Comprehensive, validated training configuration for GraphSentinel GNN models."""

    # 1. Model Architecture
    model_type: str = "graphsage"  # "graphsage" | "gat"
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    heads: int = 4  # GAT only (heads * head_dim == hidden_dim)
    head_dim: int = 16  # GAT only
    edge_embed_dim: int = 16
    negative_slope: float = 0.2  # LeakyReLU slope in GAT / scoring head
    user_feat_dim: int = NODE_FEATURE_DIM  # 4
    host_feat_dim: int = NODE_FEATURE_DIM  # 4
    edge_attr_dim: int = EDGE_FEATURE_DIM  # 4

    # 2. Optimizer Settings
    optimizer_type: str = "AdamW"  # "AdamW" | "Adam" | "SGD"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    eps: float = 1e-8
    betas: tuple[float, float] = (0.9, 0.999)
    momentum: float = 0.9  # SGD only

    # 3. Learning Rate Scheduler
    scheduler_type: str = "cosine"  # "cosine" | "step" | "linear" | "none"
    warmup_steps: int = 0
    min_lr: float = 1e-6
    step_size: int = 5  # StepLR epoch frequency
    gamma: float = 0.5  # StepLR decay factor

    # 4. Training Dynamics & Loss
    batch_size: int = 128
    num_negatives: int = 5
    margin: float = 1.0  # Gamma in MarginRankingLoss
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0  # Gradient clipping norm
    num_epochs: int = 10
    patience: int = 5  # Early stopping patience in epochs
    min_delta: float = 1e-4  # Minimum metric improvement for early stopping

    # 5. Temporal Sampling & Neighborhood Expansion
    fanout: list[int] = field(default_factory=lambda: [15, 10])
    negative_strategy: str = "uniform"  # "uniform" | "degree_aware"
    corruption_mode: str = "dst_host"  # "dst_host" | "src_host" | "user" | "mixed"
    mixed_branches: tuple[str, str] = ("dst_host", "src_host")
    max_collision_retries: int = 5
    degree_power: float = 0.75
    compact_tracker: bool = True
    e_subbatch_target: int | None = 90000
    emergency_max_nodes: int | None = None
    emergency_max_edges: int | None = None

    # 6. Chronological Boundaries (D4)
    train_start_time: int = TRAIN_START_TIME  # 0
    train_end_time: int = TRAIN_END_TIME  # 691,200 (Day 8.0)
    val_start_time: int = VAL_START_TIME  # 691,200
    val_end_time: int = VAL_END_TIME  # 1,036,800 (Day 12.0)
    max_train_events: int | None = None  # None for full partition, integer for smoke test
    max_val_events: int | None = None
    total_optimizer_steps: int | None = None

    # 7. Hardware, Memory & Precision
    device: str = "cuda"  # "cuda" | "cpu"
    use_amp: bool = False  # Automatic Mixed Precision
    empty_cache_frequency: int = 100  # Steps between cache empty checks
    max_vram_gb: float = 3.5  # Safety ceiling below 4.0 GB physical VRAM
    max_ram_percent: float = 95.0

    # 8. Evaluation & Model Selection
    eval_every_epochs: int = 1
    eval_budgets: tuple[int, ...] = (50, 100, 500, 1000)
    primary_metric: str = "recall_at_100"  # recall_at_{50,100,500,1000} or val_loss
    metric_mode: str = "max"  # "max" for recall, "min" for loss

    # 9. Artifact Paths & Checkpointing
    standardizer_path: str | None = None
    stream_cache_dir: str | None = None
    output_dir: str = "experiments/gnn_train"
    checkpoint_dir: str = "experiments/gnn_train/checkpoints"
    log_dir: str = "experiments/gnn_train/logs"
    resume_checkpoint_path: str | None = None
    save_latest: bool = True
    save_best: bool = True

    # 10. Reproducibility
    seed: int = 42
    deterministic: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters upon initialization."""
        self.validate()

    def validate(self) -> None:
        """Validate all configuration invariants, raising ValueError for invalid settings."""
        # Model architecture
        if self.model_type.lower() not in ("graphsage", "gat"):
            raise ValueError(
                f"Unsupported model_type '{self.model_type}'. Expected 'graphsage' or 'gat'."
            )
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.model_type.lower() == "gat":
            if self.heads <= 0 or self.head_dim <= 0:
                raise ValueError("heads and head_dim must be positive for GAT.")
            if self.heads * self.head_dim != self.hidden_dim:
                raise ValueError(
                    f"GAT heads ({self.heads}) * head_dim ({self.head_dim}) = "
                    f"{self.heads * self.head_dim} != hidden_dim ({self.hidden_dim})."
                )

        # Optimizer
        if self.optimizer_type.lower() not in ("adamw", "adam", "sgd"):
            raise ValueError(f"Unsupported optimizer_type '{self.optimizer_type}'.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")

        # Training dynamics
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.num_negatives <= 0:
            raise ValueError(f"num_negatives must be positive, got {self.num_negatives}")
        if self.margin <= 0:
            raise ValueError(f"margin must be positive, got {self.margin}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive, "
                f"got {self.gradient_accumulation_steps}"
            )
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, got {self.max_grad_norm}")
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}")

        # Methodological Decision D4 boundaries
        if self.train_start_time < 0 or self.train_end_time <= self.train_start_time:
            raise ValueError("Invalid train boundary timestamps.")
        if self.train_end_time != TRAIN_END_TIME:
            raise ValueError(
                f"train_end_time must equal frozen D4 boundary {TRAIN_END_TIME}, "
                f"got {self.train_end_time}."
            )
        if self.val_start_time != VAL_START_TIME or self.val_end_time != VAL_END_TIME:
            raise ValueError(
                "Validation boundaries must match frozen D4 boundaries [691200, 1036800)."
            )

        # Metric mode
        if self.metric_mode not in ("max", "min"):
            raise ValueError(f"metric_mode must be 'max' or 'min', got '{self.metric_mode}'.")

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to serializable dictionary."""
        d = asdict(self)
        # Ensure tuples are converted to lists for clean YAML
        d["betas"] = list(self.betas)
        d["mixed_branches"] = list(self.mixed_branches)
        d["eval_budgets"] = list(self.eval_budgets)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        """Create TrainingConfig from dictionary with proper type conversions."""
        data_copy = dict(data)
        if "betas" in data_copy and isinstance(data_copy["betas"], (list, tuple)):
            data_copy["betas"] = (float(data_copy["betas"][0]), float(data_copy["betas"][1]))
        if "mixed_branches" in data_copy and isinstance(data_copy["mixed_branches"], (list, tuple)):
            data_copy["mixed_branches"] = (
                str(data_copy["mixed_branches"][0]),
                str(data_copy["mixed_branches"][1]),
            )
        if "eval_budgets" in data_copy and isinstance(data_copy["eval_budgets"], (list, tuple)):
            data_copy["eval_budgets"] = tuple(int(x) for x in data_copy["eval_budgets"])
        return cls(**data_copy)

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        """Load configuration from YAML file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
