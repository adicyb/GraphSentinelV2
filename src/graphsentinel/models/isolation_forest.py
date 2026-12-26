"""Isolation Forest anomaly detection baseline on causal behavioral feature representations."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from graphsentinel.models.base import BaselineModel


class IsolationForestBaseline(BaselineModel):
    """Isolation Forest anomaly detection baseline for enterprise lateral movement.

    Scores tabular behavioral features extracted by StreamingBehavioralExtractor.

    Attributes:
        model_name: "IsolationForest"
        score_direction: "higher_is_more_anomalous"
            sklearn's score_samples() outputs negative values (lower means more anomalous).
            This baseline inverts the sign: S(x) = -score_samples(x), ensuring that
            higher scores indicate higher abnormality and alert priority.
    """

    model_name: str = "IsolationForest"
    score_direction: str = "higher_is_more_anomalous"

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float | str = "auto",
        max_samples: int | float | str = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.is_fitted: bool = False
        self.n_train_samples_: int = 0

    def fit(self, X: np.ndarray, **kwargs: Any) -> IsolationForestBaseline:
        """Fit Isolation Forest strictly on Training Split feature representations.

        Args:
            X: 2D numpy array or memmap of shape (N, D) from the training partition (t < 691,200s).

        Note: Red Team labels must NEVER be passed or used.
        """
        if X.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {X.shape}")

        if isinstance(X, np.memmap):
            # Verify finiteness chunk-by-chunk to avoid copying multi-GB memmaps into RAM
            chunk_rows = 1_000_000
            n_rows = X.shape[0]
            has_non_finite = False
            for start in range(0, n_rows, chunk_rows):
                chunk = X[start : min(start + chunk_rows, n_rows)]
                if not np.isfinite(chunk).all():
                    has_non_finite = True
                    if X.flags.writeable:
                        np.nan_to_num(chunk, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)
                    else:
                        raise ValueError(
                            "Read-only memmap contains non-finite values; sanitize before fit()."
                        )
            if has_non_finite and X.flags.writeable:
                X.flush()
            self.model.fit(X)
        else:
            clean_X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
            self.model.fit(clean_X)

        self.is_fitted = True
        self.n_train_samples_ = X.shape[0]
        return self

    def predict_scores(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """Compute inverted anomaly scores (supports optional batched evaluation).

        Returns:
            1D float32 array where higher score = more anomalous.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fit before computing anomaly scores")
        if X.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {X.shape}")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        n_rows = X.shape[0]
        if n_rows == 0:
            return np.empty((0,), dtype=np.float32)

        if batch_size is None or n_rows <= batch_size:
            clean_X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
            # sklearn score_samples returns opposite of anomaly score (lower is more abnormal)
            # Invert so higher is more anomalous
            orig_n_jobs = getattr(self.model, "n_jobs", 1)
            if batch_size is not None:
                self.model.n_jobs = 1
            try:
                raw_scores = self.model.score_samples(clean_X)
            finally:
                self.model.n_jobs = orig_n_jobs
            scores = (-raw_scores).astype(np.float32)
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite anomaly scores produced by {self.model_name}")
            return scores

        out = np.empty((n_rows,), dtype=np.float32)
        orig_n_jobs = getattr(self.model, "n_jobs", 1)
        self.model.n_jobs = 1
        try:
            for start in range(0, n_rows, batch_size):
                end = min(start + batch_size, n_rows)
                clean_chunk = np.nan_to_num(X[start:end], nan=0.0, posinf=1e6, neginf=-1e6)
                chunk_scores = (-self.model.score_samples(clean_chunk)).astype(np.float32)
                if not np.isfinite(chunk_scores).all():
                    raise ValueError(f"Non-finite anomaly scores produced by {self.model_name}")
                out[start:end] = chunk_scores
        finally:
            self.model.n_jobs = orig_n_jobs
        return out

    def save(self, path: Path | str) -> None:
        """Serialize model, parameters, and metadata to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "n_estimators": self.n_estimators,
                    "contamination": self.contamination,
                    "max_samples": self.max_samples,
                    "random_state": self.random_state,
                    "is_fitted": self.is_fitted,
                    "n_train_samples_": self.n_train_samples_,
                    "score_direction": self.score_direction,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path | str) -> IsolationForestBaseline:
        """Load serialized model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        instance = cls(
            n_estimators=data["n_estimators"],
            contamination=data["contamination"],
            max_samples=data["max_samples"],
            random_state=data["random_state"],
        )
        instance.model = data["model"]
        instance.is_fitted = data["is_fitted"]
        instance.n_train_samples_ = data["n_train_samples_"]
        instance.score_direction = data["score_direction"]
        return instance
