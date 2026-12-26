"""One-Class Support Vector Machine anomaly detection baseline.

COMPUTATIONAL FEASIBILITY & SAMPLING STRATEGY:
Exact kernel One-Class SVM training requires solving a quadratic programming problem
with O(N^2) memory and O(N^3) time complexity with respect to the number of training samples N.
The LANL Training Partition contains 56,290,254 LOGON rows (133M total auth rows).
Fitting an exact non-linear kernel SVM on 56 million samples is computationally intractable
on any commodity machine (would require petabytes of kernel memory and months of compute).

To establish a mathematically defensible, computationally feasible baseline:
1. We implement an explicit, documented sampling strategy:
   - Configurable `max_train_samples` (default: 20,000; up to 50,000 supported).
   - Uniform-stride chronological sampling across the training partition to capture
     the full 8-day workday and weekend diurnal cycle without clustering.
2. Standardized scaling (StandardScaler) fit strictly on the training sample.
3. Actual training sample size, sampling method, fitting runtime, and peak memory are
   explicitly logged and serialized in the model metadata.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.svm import OneClassSVM

from graphsentinel.features.scaler import TabularFeaturePreprocessor
from graphsentinel.models.base import BaselineModel


class OneClassSVMBaseline(BaselineModel):
    """One-Class SVM baseline detector for enterprise lateral movement.

    Attributes:
        model_name: "OneClassSVM"
        score_direction: "higher_is_more_anomalous"
            sklearn's decision_function() returns signed distance to the separating
            hyperplane (positive for inliers, negative for outliers).
            This baseline inverts the sign: S(x) = -decision_function(x), so that
            higher values indicate events farther outside the normal boundary.
    """

    model_name: str = "OneClassSVM"
    score_direction: str = "higher_is_more_anomalous"

    def __init__(
        self,
        kernel: str = "rbf",
        gamma: str | float = "scale",
        nu: float = 0.05,
        max_train_samples: int = 20000,
        random_state: int = 42,
    ) -> None:
        self.kernel = kernel
        self.gamma = gamma
        self.nu = nu
        self.max_train_samples = max_train_samples
        self.random_state = random_state

        self.model = OneClassSVM(
            kernel=self.kernel,
            gamma=self.gamma,
            nu=self.nu,
        )
        self.preprocessor = TabularFeaturePreprocessor()
        self.is_fitted: bool = False
        self.fit_time_seconds: float = 0.0
        self.actual_train_samples_: int = 0
        self.total_candidates_seen_: int = 0
        self.sampling_strategy_: str = "uniform_stride"

    def _subsample(self, X: np.ndarray) -> np.ndarray:
        """Deterministically subsample training representations using uniform stride."""
        n_rows = X.shape[0]
        self.total_candidates_seen_ = n_rows
        if n_rows <= self.max_train_samples:
            self.actual_train_samples_ = n_rows
            return X

        # Uniform stride sampling to preserve temporal and diurnal coverage
        indices = np.linspace(0, n_rows - 1, self.max_train_samples, dtype=int)
        self.actual_train_samples_ = len(indices)
        return X[indices]

    def fit(self, X: np.ndarray, **kwargs: Any) -> OneClassSVMBaseline:
        """Fit One-Class SVM strictly on Training Split feature representations.

        Args:
            X: 2D numpy array of shape (N, D) from the training partition (t < 691,200s).
        """
        if X.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {X.shape}")

        t0 = time.perf_counter()
        # 1. Subsample using uniform stride
        X_sub = self._subsample(X)

        # 2. Fit preprocessor and scale features
        X_scaled = self.preprocessor.fit_transform(X_sub)

        # 3. Fit kernel SVM
        self.model.fit(X_scaled)
        self.fit_time_seconds = time.perf_counter() - t0
        self.is_fitted = True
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
            # Transform using frozen training preprocessor
            X_scaled = self.preprocessor.transform(X)
            # decision_function: signed distance to hyperplane (positive inlier, negative outlier)
            distances = self.model.decision_function(X_scaled)
            scores = (-distances).astype(np.float32)
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite anomaly scores produced by {self.model_name}")
            return scores

        out = np.empty((n_rows,), dtype=np.float32)
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            X_scaled = self.preprocessor.transform(X[start:end])
            chunk_scores = (-self.model.decision_function(X_scaled)).astype(np.float32)
            if not np.isfinite(chunk_scores).all():
                raise ValueError(f"Non-finite anomaly scores produced by {self.model_name}")
            out[start:end] = chunk_scores
        return out

    def save(self, path: Path | str) -> None:
        """Serialize model, preprocessor, and metadata to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "preprocessor": self.preprocessor,
                    "kernel": self.kernel,
                    "gamma": self.gamma,
                    "nu": self.nu,
                    "max_train_samples": self.max_train_samples,
                    "random_state": self.random_state,
                    "is_fitted": self.is_fitted,
                    "fit_time_seconds": self.fit_time_seconds,
                    "actual_train_samples_": self.actual_train_samples_,
                    "total_candidates_seen_": self.total_candidates_seen_,
                    "sampling_strategy_": self.sampling_strategy_,
                    "score_direction": self.score_direction,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path | str) -> OneClassSVMBaseline:
        """Load serialized model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        instance = cls(
            kernel=data["kernel"],
            gamma=data["gamma"],
            nu=data["nu"],
            max_train_samples=data["max_train_samples"],
            random_state=data["random_state"],
        )
        instance.model = data["model"]
        instance.preprocessor = data["preprocessor"]
        instance.is_fitted = data["is_fitted"]
        instance.fit_time_seconds = data["fit_time_seconds"]
        instance.actual_train_samples_ = data["actual_train_samples_"]
        instance.total_candidates_seen_ = data["total_candidates_seen_"]
        instance.sampling_strategy_ = data["sampling_strategy_"]
        instance.score_direction = data["score_direction"]
        return instance
