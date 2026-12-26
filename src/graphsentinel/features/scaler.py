"""Feature preprocessor and scaler with strict chronological training isolation."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from graphsentinel.features.behavioral import NUMERIC_FEATURE_NAMES


class TabularFeaturePreprocessor:
    """Scales and sanitizes tabular behavioral feature matrices.

    ENFORCEMENT:
    Must be fit exclusively on Training Split features (t < 691,200s).
    Transforms Validation and Test splits using the frozen training parameters.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
        self.is_fitted: bool = False
        self.feature_names: tuple[str, ...] = NUMERIC_FEATURE_NAMES
        self.n_features_: int = len(NUMERIC_FEATURE_NAMES)

    def fit(self, X: np.ndarray) -> TabularFeaturePreprocessor:
        """Fit scaler strictly on training partition features."""
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_} features, got shape {X.shape}"
            )
        # Sanitize any infinite or nan values prior to fitting
        clean_X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        self.scaler.fit(clean_X)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using the fitted training parameters."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fit on training data before transform")
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_} features, got shape {X.shape}"
            )
        clean_X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        scaled = self.scaler.transform(clean_X)
        return np.nan_to_num(scaled, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on training data and transform in a single call."""
        return self.fit(X).transform(X)

    def save(self, path: Path | str) -> None:
        """Serialize fitted preprocessor to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(
                {
                    "scaler": self.scaler,
                    "is_fitted": self.is_fitted,
                    "feature_names": self.feature_names,
                    "n_features_": self.n_features_,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path | str) -> TabularFeaturePreprocessor:
        """Load serialized preprocessor from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        instance = cls()
        instance.scaler = data["scaler"]
        instance.is_fitted = data["is_fitted"]
        instance.feature_names = data["feature_names"]
        instance.n_features_ = data["n_features_"]
        return instance
