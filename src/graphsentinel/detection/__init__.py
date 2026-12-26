"""Anomaly detection scorers, score calibrators, and threshold selection engines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from graphsentinel.detection.scoring import ScoredEvent, scored_event_sort_key

if TYPE_CHECKING:
    from graphsentinel.detection.inference import (
        DEFAULT_ALERT_BUDGETS_PER_DAY,
        SCORE_DIRECTION,
        CheckpointPredictor,
        InferenceAlert,
        InferenceMetrics,
        InferenceRunResult,
        TemporalInferenceEngine,
        TopKAlertBuffer,
    )

_INFERENCE_EXPORTS = frozenset(
    {
        "DEFAULT_ALERT_BUDGETS_PER_DAY",
        "SCORE_DIRECTION",
        "CheckpointPredictor",
        "InferenceAlert",
        "InferenceMetrics",
        "InferenceRunResult",
        "TemporalInferenceEngine",
        "TopKAlertBuffer",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve inference exports so importing scoring does not load training."""
    if name in _INFERENCE_EXPORTS:
        from graphsentinel.detection import inference

        val = getattr(inference, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "DEFAULT_ALERT_BUDGETS_PER_DAY",
    "SCORE_DIRECTION",
    "CheckpointPredictor",
    "InferenceAlert",
    "InferenceMetrics",
    "InferenceRunResult",
    "ScoredEvent",
    "TemporalInferenceEngine",
    "TopKAlertBuffer",
    "scored_event_sort_key",
]
