"""First-Seen-Edge anomaly detection baseline for host-to-host interaction graphs.

CRITICAL METHODOLOGICAL DOCUMENTATION:
Graph-Semantic Disagreement:
- First-Seen-Edge Baseline: Defined over HOST -> HOST (src_computer -> dst_computer) edges.
- Proposed Future GNN (Phase 5): Formulated over USER -> destination HOST authentication graphs.
- Canonical Evaluation Unit: (time, src_user, src_computer, dst_computer).

This implementation preserves the HOST -> HOST definition mandated by the research
methodology and records this structural divergence for resolution in Phase 5.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from graphsentinel.models.base import BaselineModel
from graphsentinel.schema.events import AuthEvent, SecurityEvent


class FirstSeenEdgeBaseline(BaselineModel):
    """First-Seen-Edge baseline detector tracking host-to-host authentication novelty.

    Scores events based on whether the directed host pair (src_computer -> dst_computer)
    has ever been observed in historical telemetry prior to the current event.

    Attributes:
        model_name: "FirstSeenEdge"
        score_direction: "higher_is_more_anomalous" (1.0 = novel, 0.0 = known)
        update_during_eval: If True, novel edges observed during validation/test are
            added to the known set upon first encounter, suppressing duplicate alerts
            for subsequent occurrences of the same edge. If False, the known set remains
            strictly frozen as of the end of the training partition.
    """

    model_name: str = "FirstSeenEdge"
    score_direction: str = "higher_is_more_anomalous"

    def __init__(self, update_during_eval: bool = True) -> None:
        self.update_during_eval: bool = update_during_eval
        self.seen_host_edges: set[tuple[str, str]] = set()
        self.n_edges_at_train_end: int = 0
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, **kwargs: Any) -> FirstSeenEdgeBaseline:
        """Stub for array-based interface compatibility."""
        self.is_fitted = True
        return self

    def fit_events(self, events: Iterable[AuthEvent | SecurityEvent]) -> FirstSeenEdgeBaseline:
        """Populate known historical edges from the Training Split stream (t < 691,200s).

        Cold-Start Behavior:
        All host pairs observed during the training period are absorbed into
        `seen_host_edges`. Edges seen during training are deemed known background topology.
        """
        for ev in events:
            auth = ev.auth if isinstance(ev, SecurityEvent) else ev
            if auth is not None:
                self.seen_host_edges.add((auth.src_computer, auth.dst_computer))
        self.n_edges_at_train_end = len(self.seen_host_edges)
        self.is_fitted = True
        return self

    def score_event(self, event: AuthEvent | SecurityEvent) -> float:
        """Score an individual event.

        Returns:
            1.0 if the directed host edge (src_computer -> dst_computer) is novel.
            0.0 if the edge has been previously seen.

        Duplicate Handling:
            If update_during_eval is True, the first occurrence of a novel host pair
            yields 1.0, and the pair is immediately added to the known set so subsequent
            repeated occurrences yield 0.0.
        """
        auth = event.auth if isinstance(event, SecurityEvent) else event
        if auth is None:
            raise ValueError("Event does not contain valid authentication telemetry")

        edge = (auth.src_computer, auth.dst_computer)
        if edge in self.seen_host_edges:
            return 0.0

        # Novel edge
        if self.update_during_eval:
            self.seen_host_edges.add(edge)
        return 1.0

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Score from tabular features using the is_first_seen_host_to_host feature column.

        Column index 24 corresponds to is_first_seen_host_to_host in NUMERIC_FEATURE_NAMES.
        """
        # Feature index 24 is is_first_seen_host_to_host
        if X.ndim != 2 or X.shape[1] < 25:
            raise ValueError("Expected feature matrix with at least 25 columns")
        return X[:, 24].astype(np.float32)

    def save(self, path: Path | str) -> None:
        """Serialize baseline state to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(
                {
                    "update_during_eval": self.update_during_eval,
                    "seen_host_edges": self.seen_host_edges,
                    "n_edges_at_train_end": self.n_edges_at_train_end,
                    "is_fitted": self.is_fitted,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path | str) -> FirstSeenEdgeBaseline:
        """Load serialized baseline state from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        instance = cls(update_during_eval=data["update_during_eval"])
        instance.seen_host_edges = data["seen_host_edges"]
        instance.n_edges_at_train_end = data["n_edges_at_train_end"]
        instance.is_fitted = data["is_fitted"]
        return instance
