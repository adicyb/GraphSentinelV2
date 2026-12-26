"""Tests for streaming behavioral feature extraction, causality, and scaling."""

from __future__ import annotations

import numpy as np
import pytest

from graphsentinel.features.behavioral import (
    NUMERIC_FEATURE_NAMES,
    BehavioralFeatures,
    StreamingBehavioralExtractor,
)
from graphsentinel.features.scaler import TabularFeaturePreprocessor
from graphsentinel.schema.events import AuthEvent, SecurityEvent


def _make_auth(
    time: int,
    src_user: str = "U100@DOM1",
    dst_user: str = "U100@DOM1",
    src_comp: str = "C100",
    dst_comp: str = "C200",
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    orientation: str = "LogOn",
    result: str = "Success",
) -> AuthEvent:
    return AuthEvent(
        time=time,
        src_user=src_user,
        dst_user=dst_user,
        src_computer=src_comp,
        dst_computer=dst_comp,
        auth_type=auth_type,
        logon_type=logon_type,
        orientation=orientation,
        result=result,
    )


class TestStreamingBehavioralExtractor:
    """Test suite for StreamingBehavioralExtractor."""

    def test_causal_guarantee_first_seen_and_prior_counts(self) -> None:
        """First event for a user/edge must have prior count 0 and first_seen == 1.0."""
        extractor = StreamingBehavioralExtractor()
        ev1 = _make_auth(time=100, src_user="U1", src_comp="C1", dst_comp="C2")

        feat1 = extractor.extract_features(ev1)
        assert feat1.user_total_auths == 0
        assert feat1.is_first_seen_user_to_host == 1.0
        assert feat1.user_to_host_prior_count == 0
        assert feat1.is_first_seen_host_to_host == 1.0
        assert feat1.host_to_host_prior_count == 0
        assert feat1.user_time_since_last_auth == -1.0

        # State has NOT been updated yet!
        feat1_again = extractor.extract_features(ev1)
        assert feat1_again.user_total_auths == 0
        assert feat1_again.is_first_seen_user_to_host == 1.0

        # Now update state
        extractor.update_state(ev1)

        # Second event for same user and edge at time 200
        ev2 = _make_auth(time=200, src_user="U1", src_comp="C1", dst_comp="C2")
        feat2 = extractor.extract_features(ev2)
        assert feat2.user_total_auths == 1
        assert feat2.is_first_seen_user_to_host == 0.0
        assert feat2.user_to_host_prior_count == 1
        assert feat2.is_first_seen_host_to_host == 0.0
        assert feat2.host_to_host_prior_count == 1
        assert feat2.user_time_since_last_auth == 100.0  # 200 - 100

    def test_rolling_window_counts(self) -> None:
        """Rolling window counts must prune events older than 1 hour and 24 hours."""
        extractor = StreamingBehavioralExtractor()

        # Event at t=1000
        ev1 = _make_auth(time=1000, src_user="U_BURST")
        extractor.extract_and_update(ev1)

        # Event at t=2000 (within 1h)
        ev2 = _make_auth(time=2000, src_user="U_BURST")
        feat2 = extractor.extract_and_update(ev2)
        assert feat2.user_auth_count_1h == 1
        assert feat2.user_auth_count_24h == 1

        # Event at t=5000 (4000s after ev1, > 1h=3600s, but < 24h=86400s)
        ev3 = _make_auth(time=5000, src_user="U_BURST")
        feat3 = extractor.extract_and_update(ev3)
        # In last 1h (3600s, i.e. >= 1400s): only ev2 at 2000 is within 1h.
        assert feat3.user_auth_count_1h == 1
        # In last 24h: both ev1 and ev2
        assert feat3.user_auth_count_24h == 2

        # Event at t=100000 (> 24h from ev1, ev2, ev3)
        ev4 = _make_auth(time=100000, src_user="U_BURST")
        feat4 = extractor.extract_and_update(ev4)
        assert feat4.user_auth_count_1h == 0
        assert feat4.user_auth_count_24h == 0
        assert feat4.user_total_auths == 3

    def test_failure_ratio_tracking(self) -> None:
        """Failure ratio and failure counts should accurately reflect past events."""
        extractor = StreamingBehavioralExtractor()

        # Success at t=100
        extractor.extract_and_update(_make_auth(time=100, src_user="U_FAIL", result="Success"))
        # Fail at t=200
        extractor.extract_and_update(_make_auth(time=200, src_user="U_FAIL", result="Fail"))
        # Fail at t=300
        extractor.extract_and_update(_make_auth(time=300, src_user="U_FAIL", result="Fail"))

        # Next event at t=400: user had 1 success, 2 fails = 2/3 ratio
        feat = extractor.extract_features(_make_auth(time=400, src_user="U_FAIL"))
        assert feat.user_total_auths == 3
        assert feat.user_success_count == 1
        assert feat.user_fail_count == 2
        assert pytest.approx(feat.user_fail_ratio, 0.001) == 2.0 / 3.0
        assert feat.user_fail_count_1h == 2

    def test_host_to_host_novelty_independent_of_user(self) -> None:
        """Host-to-host novelty should be 0 even if a different user logs in across known hosts."""
        extractor = StreamingBehavioralExtractor()

        # User A from C1 -> C2
        ev_a = _make_auth(time=100, src_user="UserA", src_comp="C1", dst_comp="C2")
        extractor.extract_and_update(ev_a)

        # User B from C1 -> C2
        ev_b = _make_auth(time=200, src_user="UserB", src_comp="C1", dst_comp="C2")
        feat = extractor.extract_features(ev_b)
        # UserB to C2 is novel for UserB
        assert feat.is_first_seen_user_to_host == 1.0
        # But C1 -> C2 is NOT novel for host-to-host!
        assert feat.is_first_seen_host_to_host == 0.0
        assert feat.host_to_host_prior_count == 1

    def test_feature_vector_conversion(self) -> None:
        """to_feature_vector() must produce float32 array with correct length."""
        extractor = StreamingBehavioralExtractor()
        ev = _make_auth(time=3600 * 14 + 120, src_user="U1", src_comp="C1", dst_comp="C2")
        feat = extractor.extract_features(ev)

        vec = feat.to_feature_vector()
        assert isinstance(vec, np.ndarray)
        assert vec.dtype == np.float32
        assert len(vec) == len(NUMERIC_FEATURE_NAMES)
        assert not np.isnan(vec).any()

    def test_security_event_interoperability(self) -> None:
        """Extractor must seamlessly accept SecurityEvent wrapping AuthEvent."""
        extractor = StreamingBehavioralExtractor()
        auth = _make_auth(time=1000)
        sec_ev = SecurityEvent.from_auth(auth)

        feat = extractor.extract_and_update(sec_ev)
        assert isinstance(feat, BehavioralFeatures)
        assert feat.primary_key == auth.primary_key


class TestTabularFeaturePreprocessor:
    """Test suite for TabularFeaturePreprocessor."""

    def test_fit_and_transform(self, tmp_path) -> None:
        """Verify scaler standardization, save/load, and dimension validation."""
        preprocessor = TabularFeaturePreprocessor()
        rng = np.random.default_rng(42)
        n_feats = len(NUMERIC_FEATURE_NAMES)
        X_train = rng.standard_normal((100, n_feats)).astype(np.float32)

        # Before fit, transform raises
        with pytest.raises(RuntimeError):
            preprocessor.transform(X_train)

        # Fit transform
        X_scaled = preprocessor.fit_transform(X_train)
        assert X_scaled.shape == (100, n_feats)
        # Scaled features should have ~0 mean and ~1 std
        assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-1)
        assert np.allclose(X_scaled.std(axis=0), 1.0, atol=1e-1)

        # Serialization test
        save_file = tmp_path / "scaler.pkl"
        preprocessor.save(save_file)
        loaded = TabularFeaturePreprocessor.load(save_file)
        assert loaded.is_fitted
        X_loaded_scaled = loaded.transform(X_train)
        assert np.array_equal(X_scaled, X_loaded_scaled)
