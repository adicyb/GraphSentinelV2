"""Production-quality edge feature standardizer for temporal heterogeneous GNNs.

Implements Phase 4.2 under Architectural Decision A10 and Methodological Decision D4:
- PyTorch-native edge-feature preprocessing component shared by HeteroGraphSAGE and HeteroGAT.
- Normalizes 4D dynamic edge attributes with exact schema ordering:
    Index 0: log1p_count
    Index 1: recency_days
    Index 2: lifespan_days
    Index 3: log_interval
- Maintains independent, per-relation Z-score statistics (mean and population standard deviation)
  for all six directed relations:
    R1: ("user", "logon_to", "host")
    R1_rev: ("host", "logged_on_from", "user")
    R2: ("user", "originates_at", "host")
    R2_rev: ("host", "origin_of", "user")
    R3: ("host", "communicates_with", "host")
    R3_rev: ("host", "received_from", "host")
- Zero-variance dimensions produce zero standardized output without division-by-zero or NaNs.
- Strict non-finite rejection: NaN and Inf inputs raise ValueError.
- Empty tensor preservation: (0, 4) tensors pass through with matching device and dtype.
- Strict training-only isolation: fitting on validation or test observations (t >= 691,200s)
  is strictly prohibited and rejected.
- Deterministic, streaming Welford statistical accumulation with bitwise reproducibility.
- No silent clipping: extreme finite observations are scaled linearly without truncation.
- Robust serialization with schema versioning, feature ordering, and provenance tracking.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import torch
import torch.nn as nn

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
)
from graphsentinel.models.graphsage import transform_dynamic_edge_attributes
from graphsentinel.utils.chronological import D4_SPLIT_BOUNDARIES

EDGE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "log1p_count",
    "recency_days",
    "lifespan_days",
    "log_interval",
)
SCHEMA_VERSION: Final[str] = "1.0"
TRAIN_END_TIME: Final[float] = float(D4_SPLIT_BOUNDARIES.train_end_time)  # 691,200.0s


def _rel_to_key(rel: tuple[str, str, str]) -> str:
    """Convert relation 3-tuple to canonical buffer attribute key."""
    return f"{rel[0]}__{rel[1]}__{rel[2]}"


def _key_to_rel(key: str) -> tuple[str, str, str]:
    """Convert canonical buffer attribute key back to relation 3-tuple."""
    parts = key.split("__")
    if len(parts) != 3:
        raise ValueError(f"Malformed relation key '{key}', expected 'src__rel__dst'")
    return (parts[0], parts[1], parts[2])


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Validate that tensor contains only finite numbers (no NaN or Inf)."""
    if tensor.numel() > 0:
        if torch.isnan(tensor).any():
            raise ValueError(f"Non-finite values (NaN) detected in {name}")
        if torch.isinf(tensor).any():
            raise ValueError(f"Non-finite values (Inf) detected in {name}")


class EdgeFeatureStandardizer(nn.Module):
    """Production-grade edge feature standardizer for heterogeneous graph neural networks.

    Maintains isolated Z-score normalization statistics for each of the six directed relations.
    Guarantees strict D4 chronological training isolation, zero-variance safety, empty tensor
    preservation, and bitwise deterministic reproduction.
    """

    def __init__(
        self,
        feature_names: Sequence[str] = EDGE_FEATURE_NAMES,
        schema_version: str = SCHEMA_VERSION,
        train_end_time: float = TRAIN_END_TIME,
    ) -> None:
        super().__init__()
        if tuple(feature_names) != EDGE_FEATURE_NAMES:
            raise ValueError(
                f"Invalid feature schema: expected {EDGE_FEATURE_NAMES}, got {tuple(feature_names)}"
            )
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema version: expected '{SCHEMA_VERSION}', got '{schema_version}'"
            )

        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.schema_version: str = schema_version
        self.train_end_time: float = train_end_time

        self.is_fitted: bool = False
        self.provenance_metadata: dict[str, Any] = {}

        # Welford accumulation state (float64 for numerical precision during streaming updates)
        self._counts: dict[tuple[str, str, str], int] = {rel: 0 for rel in ALL_RELATIONS}
        self._running_means: dict[tuple[str, str, str], torch.Tensor] = {
            rel: torch.zeros(EDGE_FEATURE_DIM, dtype=torch.float64) for rel in ALL_RELATIONS
        }
        self._running_m2: dict[tuple[str, str, str], torch.Tensor] = {
            rel: torch.zeros(EDGE_FEATURE_DIM, dtype=torch.float64) for rel in ALL_RELATIONS
        }

        # Registered PyTorch buffers for normalized inference and backprop
        for rel in ALL_RELATIONS:
            key = _rel_to_key(rel)
            self.register_buffer(f"mean_{key}", torch.zeros(EDGE_FEATURE_DIM, dtype=torch.float32))
            self.register_buffer(f"std_{key}", torch.ones(EDGE_FEATURE_DIM, dtype=torch.float32))
            self.register_buffer(f"count_{key}", torch.tensor(0, dtype=torch.long))

    def _get_buffer(self, name_prefix: str, rel: tuple[str, str, str]) -> torch.Tensor:
        """Retrieve registered buffer tensor by prefix and relation tuple."""
        key = _rel_to_key(rel)
        attr_name = f"{name_prefix}_{key}"
        if not hasattr(self, attr_name):
            raise KeyError(f"Unknown relation '{rel}' (buffer '{attr_name}' not found)")
        return getattr(self, attr_name)

    def get_mean(self, rel: tuple[str, str, str]) -> torch.Tensor:
        """Return fitted mean tensor for the specified relation."""
        if not self.is_fitted:
            raise RuntimeError("Standardizer has not been fitted")
        return self._get_buffer("mean", rel)

    def get_std(self, rel: tuple[str, str, str]) -> torch.Tensor:
        """Return fitted population standard deviation tensor for the specified relation."""
        if not self.is_fitted:
            raise RuntimeError("Standardizer has not been fitted")
        return self._get_buffer("std", rel)

    def get_count(self, rel: tuple[str, str, str]) -> int:
        """Return number of training observations fitted for the specified relation."""
        if not self.is_fitted:
            raise RuntimeError("Standardizer has not been fitted")
        return int(self._get_buffer("count", rel).item())

    def update(
        self,
        relation: tuple[str, str, str],
        edge_attr: torch.Tensor,
        query_time: float | None = None,
        split: str | None = None,
    ) -> None:
        """Accumulate streaming observations into Welford statistics for a specific relation.

        Args:
            relation: Directed relation 3-tuple (e.g. REL_R1).
            edge_attr: 2D tensor of transformed edge attributes (shape (E, 4)).
            query_time: Optional query timestamp. If >= train_end_time, raises ValueError.
            split: Optional partition name. If 'val' or 'test', raises ValueError.
        """
        if self.is_fitted:
            raise RuntimeError(
                "Standardizer is already fitted. Refitting on additional data is strictly "
                "prohibited to prevent data leakage and ensure training isolation."
            )

        if relation not in ALL_RELATIONS:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {ALL_RELATIONS}"
            )

        # Enforce strict Decision D4 chronological training boundary
        if query_time is not None and query_time >= self.train_end_time:
            raise ValueError(
                f"Temporal lookahead violation: Attempted to fit standardizer on observation at "
                f"t={query_time} >= train_end_time={self.train_end_time}s (Decision D4)."
            )
        if split is not None and str(split).lower() in ("val", "validation", "test"):
            raise ValueError(
                f"Partition leakage violation: Attempted to fit standardizer on split '{split}'. "
                "Fitting is strictly restricted to the Training Split (t < 691,200s)."
            )

        if not isinstance(edge_attr, torch.Tensor):
            raise TypeError(
                f"edge_attr must be a torch.Tensor, got {type(edge_attr).__name__}"
            )

        if edge_attr.numel() == 0:
            return

        if edge_attr.ndim == 1:
            edge_attr = edge_attr.unsqueeze(0)

        if edge_attr.ndim != 2 or edge_attr.size(-1) != EDGE_FEATURE_DIM:
            raise ValueError(
                f"Expected edge_attr with shape (E, {EDGE_FEATURE_DIM}), got {edge_attr.shape}"
            )

        _validate_finite_tensor(edge_attr, f"edge attributes for relation '{relation}'")

        # Convert to float64 on CPU for numerically stable accumulation
        x = edge_attr.detach().to(device="cpu", dtype=torch.float64)
        n_b = x.size(0)

        n_a = self._counts[relation]
        mu_a = self._running_means[relation]
        m2_a = self._running_m2[relation]

        mu_b = x.mean(dim=0)
        m2_b = ((x - mu_b) ** 2).sum(dim=0)

        n_total = n_a + n_b
        delta = mu_b - mu_a

        mu_total = mu_a + delta * (n_b / n_total)
        m2_total = m2_a + m2_b + (delta ** 2) * (n_a * n_b / n_total)

        self._counts[relation] = n_total
        self._running_means[relation] = mu_total
        self._running_m2[relation] = m2_total

    def finalize(
        self,
        fit_provenance: dict[str, Any] | None = None,
    ) -> EdgeFeatureStandardizer:
        """Finalize Welford accumulators into frozen registered buffers.

        Computes exact population standard deviations and identifies zero-variance dimensions.
        """
        if self.is_fitted:
            raise RuntimeError("Standardizer is already finalized.")

        device = self.mean_user__logon_to__host.device

        for rel in ALL_RELATIONS:
            key = _rel_to_key(rel)
            n = self._counts[rel]

            if n > 0:
                mean_f64 = self._running_means[rel]
                # Population variance: sigma^2 = M2 / n
                var_f64 = self._running_m2[rel] / n
                var_f64 = torch.clamp(var_f64, min=0.0)
                std_f64 = torch.sqrt(var_f64)

                mean_tensor = mean_f64.to(dtype=torch.float32, device=device)
                std_tensor = std_f64.to(dtype=torch.float32, device=device)
            else:
                # Unobserved relation: defaults to zero mean and zero std
                mean_tensor = torch.zeros(EDGE_FEATURE_DIM, dtype=torch.float32, device=device)
                std_tensor = torch.zeros(EDGE_FEATURE_DIM, dtype=torch.float32, device=device)

            self.register_buffer(f"mean_{key}", mean_tensor)
            self.register_buffer(f"std_{key}", std_tensor)
            self.register_buffer(
                f"count_{key}", torch.tensor(n, dtype=torch.long, device=device)
            )

        self.is_fitted = True
        self.provenance_metadata = {
            "schema_version": self.schema_version,
            "feature_names": list(self.feature_names),
            "train_end_time": self.train_end_time,
            "counts": {str(r): self._counts[r] for r in ALL_RELATIONS},
            "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if fit_provenance:
            self.provenance_metadata.update(fit_provenance)

        return self

    def fit(
        self,
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
        query_time: float | None = None,
        split: str | None = None,
        fit_provenance: dict[str, Any] | None = None,
    ) -> EdgeFeatureStandardizer:
        """Fit standardizer from a dictionary mapping relations to edge attribute tensors.

        Args:
            edge_attr_dict: Dictionary mapping relation 3-tuple to edge attribute tensor.
            query_time: Optional query timestamp. Must be < train_end_time.
            split: Optional split name. Must not be 'val' or 'test'.
            fit_provenance: Optional provenance dictionary.

        Returns:
            Self (fitted EdgeFeatureStandardizer).
        """
        for rel, attr in edge_attr_dict.items():
            self.update(rel, attr, query_time=query_time, split=split)
        return self.finalize(fit_provenance=fit_provenance)

    def fit_from_subgraphs(
        self,
        subgraphs: Iterable[CausalNeighborSubgraph],
        fit_provenance: dict[str, Any] | None = None,
    ) -> EdgeFeatureStandardizer:
        """Fit standardizer from a sequence of causally sampled neighborhood subgraphs.

        All subgraphs must satisfy query_time < train_end_time (Decision D4).
        """
        for subgraph in subgraphs:
            q_time = subgraph.query_time
            if q_time >= self.train_end_time:
                raise ValueError(
                    f"Temporal lookahead violation: Subgraph query_time {q_time} >= "
                    f"train_end_time {self.train_end_time}s (Decision D4)."
                )

            data = subgraph.subgraph_data
            for rel in ALL_RELATIONS:
                if rel in data.edge_types:
                    raw_attr = data[rel].edge_attr
                    if raw_attr is not None and raw_attr.numel() > 0:
                        transformed = transform_dynamic_edge_attributes(
                            raw_attr, query_time=q_time
                        )
                        self.update(rel, transformed, query_time=q_time)

        return self.finalize(fit_provenance=fit_provenance)

    def transform(
        self,
        edge_attr: torch.Tensor,
        relation: tuple[str, str, str],
    ) -> torch.Tensor:
        """Normalize dynamic edge attributes using fitted per-relation Z-score statistics.

        Mathematical Formulation:
            For feature d in {0, 1, 2, 3}:
                if std_{r, d} < 1e-7:
                    z_{i, d} = 0.0  (zero-variance dimension)
                else:
                    z_{i, d} = (x_{i, d} - mean_{r, d}) / std_{r, d}

        Properties:
            - Zero-variance dimensions produce identically 0.0.
            - Rejects NaN and Inf inputs.
            - Preserves empty tensors (shape (0, 4)).
            - No silent clipping: extreme finite observations are scaled linearly.
            - Non-in-place: clones input tensor before modification.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "EdgeFeatureStandardizer has not been fitted. "
                "Call fit() or load() before transform."
            )

        if not isinstance(edge_attr, torch.Tensor):
            raise TypeError(
                f"edge_attr must be a torch.Tensor, got {type(edge_attr).__name__}"
            )

        if relation not in ALL_RELATIONS:
            raise KeyError(
                f"Unknown relation '{relation}'. Expected one of {ALL_RELATIONS}"
            )

        # Empty tensor handling: preserve (0, 4) shape on target device
        if edge_attr.numel() == 0 or edge_attr.size(0) == 0:
            return torch.empty(
                (0, EDGE_FEATURE_DIM), dtype=edge_attr.dtype, device=edge_attr.device
            )

        if edge_attr.ndim != 2 or edge_attr.size(-1) != EDGE_FEATURE_DIM:
            raise ValueError(
                f"Expected edge_attr with shape (E, {EDGE_FEATURE_DIM}), got {edge_attr.shape}"
            )

        _validate_finite_tensor(edge_attr, f"edge attributes for relation '{relation}'")

        # Verify relation has fitted observations
        count = self.get_count(relation)
        if count == 0:
            raise KeyError(
                f"Missing fitted statistics for relation '{relation}'. Relation has 0 "
                "training observations."
            )

        mean = self.get_mean(relation).to(device=edge_attr.device, dtype=edge_attr.dtype)
        std = self.get_std(relation).to(device=edge_attr.device, dtype=edge_attr.dtype)

        # Zero-variance protection: identify constant features
        zero_var_mask = std < 1e-7

        # Replace zero std with 1.0 in denominator to avoid divide-by-zero
        safe_std = torch.where(zero_var_mask, torch.ones_like(std), std)

        # Compute pure Z-score without silent clipping
        z = (edge_attr - mean) / safe_std

        # Overwrite zero-variance dimensions with exactly 0.0
        return torch.where(zero_var_mask, torch.zeros_like(z), z)

    def inverse_transform(
        self,
        standardized_attr: torch.Tensor,
        relation: tuple[str, str, str],
    ) -> torch.Tensor:
        """Denormalize standardized edge attributes back to transformed metric scale."""
        if not self.is_fitted:
            raise RuntimeError("EdgeFeatureStandardizer has not been fitted.")

        if standardized_attr.numel() == 0 or standardized_attr.size(0) == 0:
            return torch.empty(
                (0, EDGE_FEATURE_DIM),
                dtype=standardized_attr.dtype,
                device=standardized_attr.device,
            )

        mean = self.get_mean(relation).to(
            device=standardized_attr.device, dtype=standardized_attr.dtype
        )
        std = self.get_std(relation).to(
            device=standardized_attr.device, dtype=standardized_attr.dtype
        )

        return standardized_attr * std + mean

    def save(self, path: Path | str) -> None:
        """Serialize fitted parameters and provenance metadata to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted EdgeFeatureStandardizer.")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "feature_names": list(self.feature_names),
            "train_end_time": self.train_end_time,
            "relations": [_rel_to_key(r) for r in ALL_RELATIONS],
            "means": {_rel_to_key(r): self.get_mean(r).detach().cpu() for r in ALL_RELATIONS},
            "stds": {_rel_to_key(r): self.get_std(r).detach().cpu() for r in ALL_RELATIONS},
            "counts": {_rel_to_key(r): self.get_count(r) for r in ALL_RELATIONS},
            "provenance_metadata": self.provenance_metadata,
            "is_fitted": self.is_fitted,
        }

        torch.save(payload, target)

    @classmethod
    def load(cls, path: Path | str) -> EdgeFeatureStandardizer:
        """Load serialized standardizer parameters from disk."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Standardizer checkpoint not found at {target}")

        payload = torch.load(target, weights_only=False)

        # Validate schema version and feature names
        schema_ver = payload.get("schema_version")
        if schema_ver != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema version: checkpoint version '{schema_ver}' "
                f"!= current '{SCHEMA_VERSION}'"
            )

        feat_names = tuple(payload.get("feature_names", []))
        if feat_names != EDGE_FEATURE_NAMES:
            raise ValueError(
                f"Feature ordering mismatch: checkpoint features {feat_names} "
                f"!= expected {EDGE_FEATURE_NAMES}"
            )

        train_end = payload.get("train_end_time", TRAIN_END_TIME)
        instance = cls(
            feature_names=feat_names,
            schema_version=schema_ver,
            train_end_time=train_end,
        )

        means_dict = payload.get("means", {})
        stds_dict = payload.get("stds", {})
        counts_dict = payload.get("counts", {})

        for rel in ALL_RELATIONS:
            key = _rel_to_key(rel)
            if key not in means_dict or key not in stds_dict or key not in counts_dict:
                raise ValueError(
                    f"Missing fitted statistics for relation '{rel}' in checkpoint"
                )

            mean_t = means_dict[key].to(dtype=torch.float32)
            std_t = stds_dict[key].to(dtype=torch.float32)
            count_val = int(counts_dict[key])

            _validate_finite_tensor(mean_t, f"checkpoint mean for '{rel}'")
            _validate_finite_tensor(std_t, f"checkpoint std for '{rel}'")

            instance.register_buffer(f"mean_{key}", mean_t)
            instance.register_buffer(f"std_{key}", std_t)
            instance.register_buffer(f"count_{key}", torch.tensor(count_val, dtype=torch.long))
            instance._counts[rel] = count_val

        instance.is_fitted = bool(payload.get("is_fitted", True))
        instance.provenance_metadata = payload.get("provenance_metadata", {})

        return instance
