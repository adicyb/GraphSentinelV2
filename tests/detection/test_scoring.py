"""Tests for ScoredEvent data structures and primary key alignment."""

from __future__ import annotations

from graphsentinel.detection.scoring import ScoredEvent
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent


def _make_auth(time: int) -> AuthEvent:
    return AuthEvent(
        time=time,
        src_user="U100@DOM1",
        dst_user="U100@DOM1",
        src_computer="C100",
        dst_computer="C200",
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
    )


class TestScoredEvent:
    """Test suite for ScoredEvent schema and split alignment."""

    def test_scored_event_construction_and_primary_key(self) -> None:
        """Verify ScoredEvent accurately carries primary evaluation key and split."""
        # t=100 is in Train
        auth_train = _make_auth(100)
        scored_train = ScoredEvent.from_event(
            event=auth_train,
            model_name="IsolationForest",
            score=0.85,
        )
        assert scored_train.primary_key == (100, "U100@DOM1", "C100", "C200")
        assert scored_train.split == SplitPartition.TRAIN
        assert scored_train.day_index == 0
        assert scored_train.score == 0.85
        assert scored_train.score_direction == "higher_is_more_anomalous"

        # t=700000 is in Val (Day 8)
        auth_val = _make_auth(700000)
        scored_val = ScoredEvent.from_event(
            event=auth_val,
            model_name="FirstSeenEdge",
            score=1.0,
        )
        assert scored_val.split == SplitPartition.VAL
        assert scored_val.day_index == 8

        # t=1100000 is in Test (Day 12)
        auth_test = _make_auth(1100000)
        scored_test = ScoredEvent.from_event(
            event=auth_test,
            model_name="OneClassSVM",
            score=2.34,
        )
        assert scored_test.split == SplitPartition.TEST
        assert scored_test.day_index == 12

    def test_to_dict_serialization(self) -> None:
        """Verify dictionary export matches expected keys."""
        auth = _make_auth(500)
        scored = ScoredEvent.from_event(auth, "FirstSeenEdge", 0.0)
        d = scored.to_dict()
        assert d["time"] == 500
        assert d["model_name"] == "FirstSeenEdge"
        assert d["split"] == "TRAIN"
        assert d["score"] == 0.0
        assert d["modality_mask"] == [1, 0, 0]

    def test_scored_event_sort_key(self) -> None:
        """Verify sort_key orders by score descending, then time, user, src, dst, event_id."""
        auth = _make_auth(100)
        scored = ScoredEvent.from_event(auth, "TestModel", score=2.5, event_id="eid_1")
        # (-score, time, src_user, src_computer, dst_computer, event_id)
        assert scored.sort_key == (-2.5, 100, "U100@DOM1", "C100", "C200", "eid_1")
