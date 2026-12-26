"""Focused audit unit tests verifying node structural feature semantics.

Verifies the 7 invariants required by the design review:
1. `total_events` counts canonical authentication events, not generated edge counts.
2. Self-loops (src == dst) do not double-count host events.
3. Forward and reverse message-passing edges do not double-count node statistics.
4. `in_degree` and `out_degree` have precise relation-specific semantics.
5. `distinct_hosts_contacted` and `distinct_users_contacted` correctly combine
   source and destination relationships.
6. All node statistics are queried as-of timestamp t (t' < t) and exclude events at t.
7. Repeated events update event counts correctly without inflating distinct-neighbor counts.
"""

from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


def test_worked_example_two_users_three_hosts() -> None:
    """Exact worked example verifying all node structural features across repeated events,

    simultaneous events, and local self-loops.
    """
    tracker = TemporalGraphTracker()

    # Pre-intern entities for ID tracking
    u1_id = tracker.indexer.intern_user("U1")
    u2_id = tracker.indexer.intern_user("U2")
    h1_id = tracker.indexer.intern_host("H1")
    h2_id = tracker.indexer.intern_host("H2")
    h3_id = tracker.indexer.intern_host("H3")

    # -------------------------------------------------------------
    # Step 1: Query at t = 10.0 (Cold start)
    # -------------------------------------------------------------
    ctx1 = tracker.query_event_context(10.0, "U1", "H1", "H2")
    ctx2 = tracker.query_event_context(10.0, "U2", "H1", "H2")

    # Prior to commit, all node structural features are strictly zero
    assert tracker.get_user_structural_features(u1_id) == (0.0, 0.0, 0.0, 0.0)
    assert tracker.get_user_structural_features(u2_id) == (0.0, 0.0, 0.0, 0.0)
    assert tracker.get_host_structural_features(h1_id) == (0.0, 0.0, 0.0, 0.0)
    assert tracker.get_host_structural_features(h2_id) == (0.0, 0.0, 0.0, 0.0)
    assert tracker.get_host_structural_features(h3_id) == (0.0, 0.0, 0.0, 0.0)

    # Both events share t=10.0; neither observes the other
    assert ctx1.r1_attrs[0] == 0
    assert ctx2.r1_attrs[0] == 0

    # Stage and commit batch at t = 10.0
    tracker.stage_event(10.0, "U1", "H1", "H2")
    tracker.stage_event(10.0, "U2", "H1", "H2")
    committed_t10 = tracker.commit_timestamp_batch(10.0)
    assert committed_t10 == 2

    # As-of committed state after t = 10.0:
    # U1: in=0, out=1 (H2), total_ev=1, distinct_hosts=2 (H1 origin, H2 dest)
    assert tracker.get_user_structural_features(u1_id) == (0.0, 1.0, 1.0, 2.0)
    # U2: in=0, out=1 (H2), total_ev=1, distinct_hosts=2 (H1 origin, H2 dest)
    assert tracker.get_user_structural_features(u2_id) == (0.0, 1.0, 1.0, 2.0)
    # H1: in=0 (no client), out=1 (connected to H2), total_ev=2 (from ev1 & ev2), users=2 (U1, U2)
    assert tracker.get_host_structural_features(h1_id) == (0.0, 1.0, 2.0, 2.0)
    # H2: in=1 (client H1), out=0, total_ev=2 (from ev1 & ev2), users=2 (U1, U2)
    assert tracker.get_host_structural_features(h2_id) == (1.0, 0.0, 2.0, 2.0)
    # H3: untouched
    assert tracker.get_host_structural_features(h3_id) == (0.0, 0.0, 0.0, 0.0)

    # -------------------------------------------------------------
    # Step 2: Query at t = 20.0
    # Event 3: (U1, H1, H2) - repeated logon
    # Event 4: (U1, H2, H2) - local logon / self-loop!
    # -------------------------------------------------------------
    ctx3 = tracker.query_event_context(20.0, "U1", "H1", "H2")
    ctx4 = tracker.query_event_context(20.0, "U1", "H2", "H2")

    # Event 3 sees historical edge from t=10
    assert ctx3.r1_attrs[0] == 1  # count = 1
    assert ctx3.r1_is_historical

    # Event 4 is a local logon (U1, H2, H2).
    # R1 (U1 -> H2) was already seen in Event 1 at t=10!
    assert ctx4.r1_attrs[0] == 1
    assert ctx4.r1_is_historical
    # R2 (U1 -> H2 origin) is novel at t=20 (U1 previously originated at H1)
    assert ctx4.r2_attrs[0] == 0
    assert not ctx4.r2_is_historical
    # R3 (H2 -> H2 host self-loop) is novel at t=20
    assert ctx4.r3_attrs[0] == 0
    assert not ctx4.r3_is_historical

    # Prior to commit of t=20, node statistics are identical to end of t=10!
    assert tracker.get_user_structural_features(u1_id) == (0.0, 1.0, 1.0, 2.0)
    assert tracker.get_host_structural_features(h2_id) == (1.0, 0.0, 2.0, 2.0)

    # Stage and commit batch at t = 20.0
    tracker.stage_event(20.0, "U1", "H1", "H2")
    tracker.stage_event(20.0, "U1", "H2", "H2")
    committed_t20 = tracker.commit_timestamp_batch(20.0)
    assert committed_t20 == 2

    # As-of committed state after t = 20.0:
    # U1: in=0, out=1 (logged into H2), total_ev=3 (ev 1, 3, 4), distinct_hosts=2 (H1, H2)
    # Notice: repeated event 3 and self-loop 4 did NOT inflate out_degree or distinct_hosts!
    assert tracker.get_user_structural_features(u1_id) == (0.0, 1.0, 3.0, 2.0)

    # H1: participated in event 3 as source:
    # total_ev = 2 (t=10) + 1 (ev3) = 3. Users = 2 (U1, U2).
    assert tracker.get_host_structural_features(h1_id) == (0.0, 1.0, 3.0, 2.0)

    # H2: participated in event 3 (as destination) and event 4 (as local logon self-loop):
    # Event 4 has s == d == H2!
    # With self-loop guard: H2 total_ev = 2 (t=10) + 1 (ev3) + 1 (ev4 self-loop) = 4!
    # (Without guard, it would have incorrectly become 5).
    assert tracker.get_host_structural_features(h2_id)[2] == 4.0
    # H2 users = 2 (U1, U2)
    assert tracker.get_host_structural_features(h2_id)[3] == 2.0

    # -------------------------------------------------------------
    # Step 3: Event 5 at t = 30.0: (U1, H1, H3) - new destination host H3!
    # -------------------------------------------------------------
    ctx5 = tracker.query_event_context(30.0, "U1", "H1", "H3")
    assert ctx5.r1_attrs[0] == 0  # Brand new access edge
    assert not ctx5.r1_is_historical

    tracker.stage_event(30.0, "U1", "H1", "H3")
    tracker.commit_timestamp_batch(30.0)

    # U1: out_degree now increments to 2 (H2, H3), total_ev = 4, distinct_hosts = 3 (H1, H2, H3)
    assert tracker.get_user_structural_features(u1_id) == (0.0, 2.0, 4.0, 3.0)

    # H3: in=1 (from H1), out=0, total_ev=1, distinct_users=1 (U1)
    assert tracker.get_host_structural_features(h3_id) == (1.0, 0.0, 1.0, 1.0)

    # H1: now connects to both H2 and H3 via R3: out_degree = 2, total_ev = 4
    assert tracker.get_host_structural_features(h1_id)[1] == 2.0
    assert tracker.get_host_structural_features(h1_id)[2] == 4.0


def test_self_loop_host_event_count_exact() -> None:
    """Verifies that an event with src == dst increments host event count by exactly 1."""
    tracker = TemporalGraphTracker()
    hid = tracker.indexer.intern_host("C_SERVER")

    tracker.stage_event(100.0, "U1", "C_SERVER", "C_SERVER")
    tracker.commit_timestamp_batch(100.0)

    # Exactly 1 event, not 2
    assert tracker.get_host_structural_features(hid)[2] == 1.0


def test_repeated_events_do_not_inflate_distinct_neighbors() -> None:
    """Verifies that repeated events increment total_events but do not inflate distinct sets."""
    tracker = TemporalGraphTracker()
    uid = tracker.indexer.intern_user("U_REPEAT")
    h_src = tracker.indexer.intern_host("C_SRC")
    h_dst = tracker.indexer.intern_host("C_DST")

    # Repeat same event 10 times across 10 distinct timestamps
    for step in range(10):
        t = float(step * 10)
        tracker.stage_event(t, "U_REPEAT", "C_SRC", "C_DST")
        tracker.commit_timestamp_batch(t)

    u_feat = tracker.get_user_structural_features(uid)
    assert u_feat[0] == 0.0  # in_degree = 0
    assert u_feat[1] == 1.0  # out_degree = 1 (only C_DST)
    assert u_feat[2] == 10.0  # total_events = 10
    assert u_feat[3] == 2.0  # distinct_hosts = 2 (C_SRC, C_DST)

    h_dst_feat = tracker.get_host_structural_features(h_dst)
    assert h_dst_feat[0] == 1.0  # in_degree = 1 (C_SRC)
    assert h_dst_feat[1] == 0.0  # out_degree = 0
    assert h_dst_feat[2] == 10.0  # total_events = 10
    assert h_dst_feat[3] == 1.0  # distinct_users = 1 (U_REPEAT)

    h_src_feat = tracker.get_host_structural_features(h_src)
    assert h_src_feat[0] == 0.0  # in_degree = 0
    assert h_src_feat[1] == 1.0  # out_degree = 1 (C_DST)
    assert h_src_feat[2] == 10.0  # total_events = 10
    assert h_src_feat[3] == 1.0  # distinct_users = 1 (U_REPEAT)


def test_simultaneous_events_batch_isolation() -> None:
    """Verifies that events sharing timestamp t do not alter node feature vectors during scoring."""
    tracker = TemporalGraphTracker()
    uid = tracker.indexer.intern_user("U_ISO")

    # Staging multiple events at t = 50.0
    tracker.stage_event(50.0, "U_ISO", "C1", "C2")
    tracker.stage_event(50.0, "U_ISO", "C1", "C3")

    # Before commit, node features are still uncommitted (0.0)
    assert tracker.get_user_structural_features(uid) == (0.0, 0.0, 0.0, 0.0)

    # After commit, features update atomically
    tracker.commit_timestamp_batch(50.0)
    assert tracker.get_user_structural_features(uid) == (0.0, 2.0, 2.0, 3.0)
