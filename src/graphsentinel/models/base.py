"""Abstract base classes and protocols for classical detection baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaselineModel(ABC):
    """Abstract base class for all GraphSentinel behavioral anomaly detectors."""

    model_name: str
    score_direction: str = "higher_is_more_anomalous"

    @abstractmethod
    def fit(self, X: np.ndarray, **kwargs: Any) -> BaselineModel:
        """Fit model strictly on Training Split representations (t < 691,200s)."""

    @abstractmethod
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute 1D array of anomaly scores.

        CONVENTION: Higher values MUST indicate higher abnormality / anomaly priority.
        """

    @abstractmethod
    def save(self, path: Path | str) -> None:
        """Serialize model and metadata to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path | str) -> BaselineModel:
        """Load serialized model from disk."""
