"""Unit tests for TemporalGraphTracker enforcing atomic timestamp-batch causality."""

import pytest

from graphsentinel.graph.schema import REL_R1
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


def test_score_before_update_protocol() -> None:
    tracker = TemporalGraphTracker()

    # Query event at t=100.0 before any events have been committed
    ctx_initial = tracker.query_event_context(100.0, "U1", "C1", "C2")
    assert ctx_initial.r1_attrs[0] == 0  # count = 0 (unobserved)
    assert ctx_initial.r2_attrs[0] == 0
    assert ctx_initial.r3_attrs[0] == 0
    assert not ctx_initial.r1_is_historical

    # Stage and commit event at t=100.0
    tracker.stage_event(100.0, "U1", "C1", "C2")
    committed = tracker.commit_timestamp_batch(100.0)
    assert committed == 1

    # Query same event at t=200.0 (historical edge now visible)
    ctx_subsequent = tracker.query_event_context(200.0, "U1", "C1", "C2")
    assert ctx_subsequent.r1_attrs[0] == 1  # count = 1
    assert ctx_subsequent.r1_attrs[1] == 100.0  # first_seen
    assert ctx_subsequent.r1_attrs[2] == 100.0  # last_seen
    assert ctx_subsequent.r1_is_historical


def test_atomic_timestamp_batch_invariance() -> None:
    """Verifies that events sharing timestamp t do not influence each other's pre-update context,

    and that shuffling presentation order within the same timestamp batch yields identical contexts.
    """
    events = [
        ("U1", "C1", "C2"),
        ("U1", "C1", "C3"),
        ("U2", "C1", "C2"),
        ("U1", "C1", "C2"),  # Repeat within the same timestamp second!
    ]

    t_eval = 500.0

    # Run 1: Original Order
    tracker1 = TemporalGraphTracker()
    contexts_run1 = []
    for u, s, d in events:
        ctx = tracker1.query_event_context(t_eval, u, s, d)
        contexts_run1.append((ctx.r1_attrs, ctx.r2_attrs, ctx.r3_attrs))
        tracker1.stage_event(t_eval, u, s, d)
    tracker1.commit_timestamp_batch(t_eval)

    # In Run 1, because none of the events were committed yet, event 4 (which repeats U1->C2)
    # MUST see count=0 because its peer event 1 occurred at the exact same timestamp t_eval!
    assert contexts_run1[0][0][0] == 0  # Event 1: count = 0
    # Event 4: count = 0 (peer event in same batch does not leak!)
    assert contexts_run1[3][0][0] == 0

    # Run 2: Shuffled Order (Reversed)
    tracker2 = TemporalGraphTracker()
    events_shuffled = list(reversed(events))
    contexts_run2 = {}
    for u, s, d in events_shuffled:
        ctx = tracker2.query_event_context(t_eval, u, s, d)
        contexts_run2[(u, s, d)] = (ctx.r1_attrs, ctx.r2_attrs, ctx.r3_attrs)
        tracker2.stage_event(t_eval, u, s, d)
    tracker2.commit_timestamp_batch(t_eval)

    # Verify that every event received the exact same pre-update context regardless of ordering
    for i, (u, s, d) in enumerate(events):
        assert contexts_run1[i] == contexts_run2[(u, s, d)]


def test_chronological_regression_guards() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    # Attempting to stage an event at an earlier timestamp must raise ValueError
    with pytest.raises(ValueError, match="Chronological regression"):
        tracker.stage_event(50.0, "U2", "C2", "C3")

    # Attempting to stage event with mismatched timestamp in open batch must raise RuntimeError
    tracker.stage_event(200.0, "U1", "C1", "C2")
    with pytest.raises(RuntimeError, match="Batch timestamp conflict"):
        tracker.stage_event(201.0, "U2", "C2", "C3")


def test_node_structural_features_update_post_commit() -> None:
    tracker = TemporalGraphTracker()
    uid = tracker.indexer.intern_user("U1")
    hid = tracker.indexer.intern_host("C2")

    # Before commit, degree is 0
    assert tracker.get_user_structural_features(uid) == (0.0, 0.0, 0.0, 0.0)
    assert tracker.get_host_structural_features(hid) == (0.0, 0.0, 0.0, 0.0)

    # Stage and commit
    tracker.stage_event(10.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(10.0)

    # After commit, user out-degree = 1, host in-degree = 1
    u_feat = tracker.get_user_structural_features(uid)
    h_feat = tracker.get_host_structural_features(hid)
    assert u_feat[1] == 1.0  # out-degree
    assert u_feat[2] == 1.0  # total events
    assert h_feat[3] == 1.0  # distinct users contacted (in-degree from users)


def test_finite_timestamp_validation_stage_event() -> None:
    tracker = TemporalGraphTracker()
    for bad_t in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="finite real number"):
            tracker.stage_event(bad_t, "U1", "C1", "C2")

    for bad_type in [True, False, "100.0", None]:
        with pytest.raises(TypeError, match="numeric int or float"):
            tracker.stage_event(bad_type, "U1", "C1", "C2")


def test_finite_timestamp_validation_commit_batch() -> None:
    tracker = TemporalGraphTracker()
    for bad_t in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="finite real number"):
            tracker.commit_timestamp_batch(bad_t)

    for bad_type in [True, False, "100.0"]:
        with pytest.raises(TypeError, match="numeric int or float"):
            tracker.commit_timestamp_batch(bad_type)


def test_finite_timestamp_validation_query_event_context() -> None:
    tracker = TemporalGraphTracker()
    for bad_t in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="finite real number"):
            tracker.query_event_context(bad_t, "U1", "C1", "C2")

    for bad_type in [True, False, "100.0", None]:
        with pytest.raises(TypeError, match="numeric int or float"):
            tracker.query_event_context(bad_type, "U1", "C1", "C2")


def test_commit_no_batch_none_timestamp_noop() -> None:
    tracker = TemporalGraphTracker()
    assert tracker.committed_generation == 0
    assert tracker.last_committed_time == -1.0
    res = tracker.commit_timestamp_batch(None)
    assert res == 0
    assert tracker.committed_generation == 0
    assert tracker.last_committed_time == -1.0


def test_commit_no_batch_past_timestamp_rejected() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    # Calling with t <= last_committed_time when no batch is staged
    with pytest.raises(ValueError, match="Chronological regression"):
        tracker.commit_timestamp_batch(50.0)

    with pytest.raises(ValueError, match="Chronological regression"):
        tracker.commit_timestamp_batch(100.0)


def test_commit_no_batch_future_timestamp_rejected() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    # Calling with t > last_committed_time when no batch is staged
    with pytest.raises(ValueError, match="Cannot commit non-existent batch"):
        tracker.commit_timestamp_batch(150.0)


def test_atomic_commit_precondition_validation_failure() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    gen_before = tracker.committed_generation
    users_before = tracker.committed_user_count
    hosts_before = tracker.committed_host_count

    # Timestamp mismatch (staged is 100.0, commit requested 101.0)
    with pytest.raises(ValueError, match="timestamp mismatch"):
        tracker.commit_timestamp_batch(101.0)

    assert tracker.committed_generation == gen_before
    assert tracker.committed_user_count == users_before
    assert tracker.committed_host_count == hosts_before
    assert tracker.last_committed_time == -1.0
    assert len(tracker._staged_batch) == 1
    assert tracker._current_batch_time == 100.0


def test_delta_rollback_after_mid_batch_mutation_failure() -> None:
    tracker = TemporalGraphTracker()
    # Pre-populate tracker state
    u_pre = tracker.indexer.intern_user("U_PRE")
    s_pre = tracker.indexer.intern_host("C_SRC_PRE")
    d_pre = tracker.indexer.intern_host("C_DST_PRE")

    # Set up pre-existing empty history list, zero counter, degree set, and triple
    pair_pre = (u_pre, d_pre)
    tracker.edge_history._history[REL_R1][pair_pre] = []
    tracker._user_events[u_pre] = 0
    tracker._host_events[d_pre] = 0
    tracker._user_out_degree[u_pre] = {d_pre}
    tracker._triple_history[(u_pre, s_pre, d_pre)] = 50.0

    # Commit initial state at t=50.0
    tracker._last_committed_time = 50.0
    tracker._committed_generation = 1
    tracker._committed_user_count = 1
    tracker._committed_host_count = 2

    # Stage a batch of 3 events at t=100.0
    tracker.stage_event(100.0, "U_PRE", "C_SRC_PRE", "C_DST_PRE")  # Event 1 (updates existing)
    tracker.stage_event(100.0, "U_NEW", "C_SRC_PRE", "C_DST_NEW")  # Event 2 (creates new)
    tracker.stage_event(100.0, "U_FAIL", "C_SRC_PRE", "C_DST_PRE")  # Event 3 (will fail)

    u_new = tracker.indexer.lookup_user("U_NEW")
    d_new = tracker.indexer.lookup_host("C_DST_NEW")

    # Monkeypatch edge_history.record_occurrence to fail on 7th call (event 3)
    call_count = 0
    orig_record_occurrence = tracker.edge_history.record_occurrence

    def faulty_record_occurrence(rel, src, dst, t):
        nonlocal call_count
        call_count += 1
        if call_count >= 7:
            raise RuntimeError("Injected mid-batch mutation failure on event 3")
        return orig_record_occurrence(rel, src, dst, t)

    tracker.edge_history.record_occurrence = faulty_record_occurrence

    with pytest.raises(RuntimeError, match="Injected mid-batch mutation failure on event 3"):
        tracker.commit_timestamp_batch(100.0)

    # Verify exact state restoration:
    # 1. Edge history: newly created pair removed; pre-existing pair restored to empty list
    pair_new = (u_new, d_new)
    assert pair_new not in tracker.edge_history._history[REL_R1]
    assert pair_pre in tracker.edge_history._history[REL_R1]
    assert tracker.edge_history._history[REL_R1][pair_pre] == []

    # 2. Triple history: new triple removed, pre-existing restored
    assert (u_new, s_pre, d_new) not in tracker._triple_history
    assert tracker._triple_history[(u_pre, s_pre, d_pre)] == 50.0

    # 3. Event counters: new entity counter removed, pre-existing zero counter remains 0
    assert u_new not in tracker._user_events
    assert tracker._user_events[u_pre] == 0
    assert tracker._host_events[d_pre] == 0

    # 4. Degree sets: newly added entries removed, newly created sets removed
    assert u_new not in tracker._user_out_degree
    assert tracker._user_out_degree[u_pre] == {d_pre}

    # 5. Scalar state restored
    assert tracker.last_committed_time == 50.0
    assert tracker.committed_generation == 1
    assert tracker.committed_user_count == 1
    assert tracker.committed_host_count == 2

    # 6. Staged batch buffer preserved
    assert len(tracker._staged_batch) == 3
    assert tracker._current_batch_time == 100.0


def test_tracker_properties_and_historical_triple() -> None:
    tracker = TemporalGraphTracker()
    assert isinstance(tracker.tracker_instance_id, str)
    assert len(tracker.tracker_instance_id) > 0
    assert tracker.committed_generation == 0
    assert tracker.committed_user_count == 0
    assert tracker.committed_host_count == 0

    tracker.stage_event(100.0, "U1", "C1", "C2")
    u = tracker.indexer.lookup_user("U1")
    s = tracker.indexer.lookup_host("C1")
    d = tracker.indexer.lookup_host("C2")

    # Before commit, triple is not historical at any timestamp
    assert not tracker.is_historical_triple(u, s, d, 100.0)
    assert not tracker.is_historical_triple(u, s, d, 200.0)

    tracker.commit_timestamp_batch(100.0)
    assert tracker.committed_generation == 1
    assert tracker.committed_user_count == 1
    assert tracker.committed_host_count == 2
    assert tracker.last_committed_time == 100.0

    # After commit:
    # Strictly prior (t <= 100.0) -> False
    assert not tracker.is_historical_triple(u, s, d, 50.0)
    assert not tracker.is_historical_triple(u, s, d, 100.0)
    # Strictly after (t > 100.0) -> True
    assert tracker.is_historical_triple(u, s, d, 100.1)
    assert tracker.is_historical_triple(u, s, d, 200.0)

