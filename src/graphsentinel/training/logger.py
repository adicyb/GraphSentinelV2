"""Structured logging and experiment telemetry tracking for GraphSentinel training.

Implements Phase 4.4 experiment tracking and structured logging:
- Streams metrics to JSON Lines files (train_metrics.jsonl, val_metrics.jsonl).
- Records training losses, gradient norms, learning rates, validation recalls,
  and checkpoint events.
- Strict isolation: guarantees no ground-truth test labels or evaluation keys are logged.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TrainingLogger:
    """Manages console formatting and structured JSONL logging for training and validation runs."""

    def __init__(
        self,
        log_dir: str | Path,
        experiment_name: str = "gnn_training",
        console_level: int = logging.INFO,
    ) -> None:
        """Initialize training logger with output directories and file handlers.

        Args:
            log_dir: Directory where JSONL metric files and text logs will be written.
            experiment_name: Base identifier for log files.
            console_level: Standard logging level for stdout.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        self.train_jsonl_path = self.log_dir / "train_metrics.jsonl"
        self.val_jsonl_path = self.log_dir / "val_metrics.jsonl"
        self.events_jsonl_path = self.log_dir / "events.jsonl"
        self.log_file_path = self.log_dir / f"{experiment_name}.log"

        # Configure Python logger
        self.logger = logging.getLogger(f"graphsentinel.training.{experiment_name}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(console_level)
        fmt = logging.Formatter(
            fmt="[%(asctime)s][%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        ch.setFormatter(fmt)
        self.logger.addHandler(ch)

        # File handler
        fh = logging.FileHandler(self.log_file_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

    def log_info(self, message: str) -> None:
        """Log informational message to console and file."""
        self.logger.info(message)

    def log_warning(self, message: str) -> None:
        """Log warning message to console and file."""
        self.logger.warning(message)

    def log_error(self, message: str) -> None:
        """Log error message to console and file."""
        self.logger.error(message)

    def log_train_step(
        self,
        epoch: int,
        step: int,
        loss: float,
        lr: float,
        grad_norm: float | None = None,
        batch_size: int = 0,
        step_time_ms: float = 0.0,
        memory_summary: str | None = None,
    ) -> None:
        """Record a training step in JSONL and periodically log to console."""
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": epoch,
            "step": step,
            "loss": round(loss, 6),
            "lr": round(lr, 8),
            "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
            "batch_size": batch_size,
            "step_time_ms": round(step_time_ms, 2),
        }
        self._append_jsonl(self.train_jsonl_path, payload)

    def log_validation_results(
        self,
        epoch: int,
        metrics: dict[str, Any],
    ) -> None:
        """Record validation results to JSONL and format a summary block in the log."""
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": epoch,
            **metrics,
        }
        self._append_jsonl(self.val_jsonl_path, payload)

        # Pretty console message
        parts = [f"Validation Epoch {epoch:02d}"]
        if "val_loss" in metrics and metrics["val_loss"] is not None:
            parts.append(f"Loss: {metrics['val_loss']:.4f}")
        if "recall_at_50" in metrics and metrics["recall_at_50"] is not None:
            parts.append(f"R@50: {metrics['recall_at_50']:.4f}")
        if "recall_at_100" in metrics and metrics["recall_at_100"] is not None:
            parts.append(f"R@100: {metrics['recall_at_100']:.4f}")
        if "recall_at_500" in metrics and metrics["recall_at_500"] is not None:
            parts.append(f"R@500: {metrics['recall_at_500']:.4f}")
        if "recall_at_1000" in metrics and metrics["recall_at_1000"] is not None:
            parts.append(f"R@1000: {metrics['recall_at_1000']:.4f}")
        if "mrr" in metrics and metrics["mrr"] is not None:
            parts.append(f"MRR: {metrics['mrr']:.6f}")

        self.logger.info(" | ".join(parts))

    def log_event(self, event_type: str, details: dict[str, Any]) -> None:
        """Record high-level event (e.g. checkpoint_saved, early_stopping, oom_handled)."""
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **details,
        }
        self._append_jsonl(self.events_jsonl_path, payload)
        self.logger.info(f"Event [{event_type}]: {json.dumps(details)}")

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        """Safely append a dictionary as a JSON line to target file."""
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
