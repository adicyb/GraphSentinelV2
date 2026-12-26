"""Tests for classical anomaly detection baselines and score conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphsentinel.features.behavioral import NUMERIC_FEATURE_NAMES
from graphsentinel.models.first_seen_edge import FirstSeenEdgeBaseline
from graphsentinel.models.isolation_forest import IsolationForestBaseline
from graphsentinel.models.one_class_svm import OneClassSVMBaseline
from graphsentinel.schema.events import AuthEvent


def _make_auth(
    time: int,
    src_comp: str = "C1",
    dst_comp: str = "C2",
    src_user: str = "U1",
) -> AuthEvent:
    return AuthEvent(
        time=time,
        src_user=src_user,
        dst_user=src_user,
        src_computer=src_comp,
        dst_computer=dst_comp,
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
    )


class TestFirstSeenEdgeBaseline:
    """Test suite for First-Seen-Edge baseline."""

    def test_training_and_novelty_scoring(self) -> None:
        """Edges seen in training yield 0.0; novel edges in eval yield 1.0."""
        baseline = FirstSeenEdgeBaseline(update_during_eval=True)

        # Train on edges (C1->C2) and (C1->C3)
        train_events = [
            _make_auth(time=100, src_comp="C1", dst_comp="C2"),
            _make_auth(time=200, src_comp="C1", dst_comp="C3"),
        ]
        baseline.fit_events(train_events)
        assert baseline.n_edges_at_train_end == 2

        # Evaluation event with known edge
        score_known = baseline.score_event(_make_auth(time=700000, src_comp="C1", dst_comp="C2"))
        assert score_known == 0.0

        # Evaluation event with novel edge (C1->C4)
        score_novel = baseline.score_event(_make_auth(time=700100, src_comp="C1", dst_comp="C4"))
        assert score_novel == 1.0

        # Repeated occurrence of C1->C4 should yield 0.0 when update_during_eval is True
        score_repeat = baseline.score_event(_make_auth(time=700200, src_comp="C1", dst_comp="C4"))
        assert score_repeat == 0.0

    def test_frozen_baseline_mode(self) -> None:
        """When update_during_eval is False, novel edges continue to score 1.0."""
        baseline = FirstSeenEdgeBaseline(update_during_eval=False)
        baseline.fit_events([_make_auth(time=100, src_comp="C1", dst_comp="C2")])

        # Novel edge
        s1 = baseline.score_event(_make_auth(time=700000, src_comp="C1", dst_comp="C5"))
        assert s1 == 1.0
        # Repeated occurrence remains 1.0 in frozen mode
        s2 = baseline.score_event(_make_auth(time=700100, src_comp="C1", dst_comp="C5"))
        assert s2 == 1.0

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Verify FirstSeenEdge persistence and reconstruction."""
        baseline = FirstSeenEdgeBaseline()
        baseline.fit_events([_make_auth(time=100, src_comp="C1", dst_comp="C2")])

        save_path = tmp_path / "first_seen.pkl"
        baseline.save(save_path)
        loaded = FirstSeenEdgeBaseline.load(save_path)

        assert loaded.is_fitted
        assert loaded.score_event(_make_auth(time=200, src_comp="C1", dst_comp="C2")) == 0.0
        assert loaded.score_event(_make_auth(time=300, src_comp="C1", dst_comp="C99")) == 1.0


class TestIsolationForestBaseline:
    """Test suite for Isolation Forest baseline."""

    def test_fit_and_score_direction(self) -> None:
        """Higher scores must indicate higher anomaly priority."""
        rng = np.random.default_rng(42)
        n_features = len(NUMERIC_FEATURE_NAMES)

        # 200 normal training samples clustered near 0
        X_train = rng.normal(loc=0.0, scale=1.0, size=(200, n_features)).astype(np.float32)

        model = IsolationForestBaseline(n_estimators=50, random_state=42)
        model.fit(X_train)
        assert model.is_fitted
        assert model.n_train_samples_ == 200

        # Normal test samples near 0
        X_normal = rng.normal(loc=0.0, scale=1.0, size=(10, n_features)).astype(np.float32)
        # Extreme anomalous test samples far away
        X_anomalous = rng.normal(loc=20.0, scale=1.0, size=(10, n_features)).astype(np.float32)

        scores_normal = model.predict_scores(X_normal)
        scores_anomalous = model.predict_scores(X_anomalous)

        # Higher is more anomalous!
        assert np.mean(scores_anomalous) > np.mean(scores_normal)

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Verify IsolationForest serialization and deterministic predictions."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, len(NUMERIC_FEATURE_NAMES))).astype(np.float32)

        model = IsolationForestBaseline(n_estimators=20, random_state=42)
        model.fit(X)
        scores_orig = model.predict_scores(X)

        save_path = tmp_path / "iforest.pkl"
        model.save(save_path)
        loaded = IsolationForestBaseline.load(save_path)

        assert loaded.is_fitted
        scores_loaded = loaded.predict_scores(X)
        assert np.allclose(scores_orig, scores_loaded)


class TestOneClassSVMBaseline:
    """Test suite for One-Class SVM baseline."""

    def test_fit_and_subsampling(self) -> None:
        """Verify uniform-stride subsampling and score direction."""
        rng = np.random.default_rng(42)
        n_features = len(NUMERIC_FEATURE_NAMES)

        # 500 samples, subsample budget 100
        X_train = rng.normal(loc=0.0, scale=1.0, size=(500, n_features)).astype(np.float32)

        model = OneClassSVMBaseline(max_train_samples=100, random_state=42)
        model.fit(X_train)

        assert model.is_fitted
        assert model.actual_train_samples_ == 100
        assert model.total_candidates_seen_ == 500
        assert model.fit_time_seconds > 0.0

        # Score direction test
        X_normal = rng.normal(loc=0.0, scale=1.0, size=(10, n_features)).astype(np.float32)
        X_anomalous = rng.normal(loc=15.0, scale=1.0, size=(10, n_features)).astype(np.float32)

        scores_normal = model.predict_scores(X_normal)
        scores_anomalous = model.predict_scores(X_anomalous)

        # Higher is more anomalous!
        assert np.mean(scores_anomalous) > np.mean(scores_normal)

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Verify OneClassSVM serialization and deterministic predictions."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(60, len(NUMERIC_FEATURE_NAMES))).astype(np.float32)

        model = OneClassSVMBaseline(max_train_samples=50, random_state=42)
        model.fit(X)
        scores_orig = model.predict_scores(X)

        save_path = tmp_path / "ocsvm.pkl"
        model.save(save_path)
        loaded = OneClassSVMBaseline.load(save_path)

        assert loaded.is_fitted
        scores_loaded = loaded.predict_scores(X)
        assert np.allclose(scores_orig, scores_loaded)
