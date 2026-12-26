"""Tests for B9 graph diagnostics logic, invariants, and label independence."""

from __future__ import annotations

from scripts.graphsentinel_b9_diagnostics_proposal import (
    DAY,
    T1,
    T2,
    PositiveRecorder,
    StateTracker,
    classify_account,
)


def _make_sample_stream():
    """Create a synthetic sequence of auth events spanning Train, Val, and Test."""
    return [
        # Train partition: t < 691200
        (100, "U1@DOM1", "C100", "C200"),
        (200, "U1@DOM1", "C100", "C200"),  # Duplicate
        (300, "C101$@DOM1", "C100", "C300"),  # Machine user
        (400, "ANONYMOUS LOGON@C586", "C500", "C586"),  # Anonymous
        (500, "SPECIAL_ACCT", "C200", "C300"),  # Other
        (600, "U2@DOM1", "C200", "C200"),  # Self loop
        # Validation partition: 691200 <= t < 1036800
        (691200 + 10, "U1@DOM1", "C100", "C200"),  # Seen in Train
        (691200 + 20, "U3@DOM1", "C100", "C400"),  # Novel in Val (U3, C100->C400)
        (691200 + 30, "U3@DOM1", "C100", "C400"),  # Duplicate in Val
        # Test partition: t >= 1036800
        (1036800 + 10, "U1@DOM1", "C100", "C200"),  # Seen in Train
        (1036800 + 20, "U3@DOM1", "C100", "C400"),  # Seen in Val, but NOT in Train!
        (1036800 + 30, "U4@DOM1", "C500", "C600"),  # Novel in Test
    ]


def test_account_classification_canonical():
    """Verify canonical classification matches Candidate_Analysis.md definitions."""
    assert classify_account("ANONYMOUS LOGON@C586") == "ANONYMOUS"
    assert classify_account("ANONYMOUS LOGON") == "ANONYMOUS"
    assert classify_account("C101$@DOM1") == "MACHINE"
    assert classify_account("U123@DOM1") == "USER"
    assert classify_account("U999") == "USER"
    assert classify_account("SVC_ACCOUNT@DOM1") == "OTHER"
    assert classify_account("ANONYMOUS_USER@DOM1") == "OTHER"


def test_frozen_training_topology_isolation():
    """Confirm that test partition's novel_vs_training does not absorb validation edges."""
    tracker = StateTracker()
    stream = _make_sample_stream()
    flags_list = []
    for t, u, s, c in stream:
        f = tracker.observe(t, u, s, c)
        flags_list.append((t, f))
    tracker.finish()

    # Find the test event with U3@DOM1, C100 -> C400 (which was introduced in Validation)
    test_val_edge_flags = [f for t, f in flags_list if t == 1036800 + 20][0]

    # It was introduced in Validation, so in Test:
    # 1. It is NOT cumulatively novel (seen in Val)
    assert test_val_edge_flags["novel_hp"] is False
    assert test_val_edge_flags["novel_uh"] is False

    # 2. It is NOT novel vs partition start (seen in Val before Test started)
    assert test_val_edge_flags["novel_hp_vs_part_start"] is False
    assert test_val_edge_flags["novel_uh_vs_part_start"] is False

    # 3. CRITICAL: It IS novel vs training (absent from Train topology!)
    assert test_val_edge_flags["novel_hp_vs_training"] is True
    assert test_val_edge_flags["novel_uh_vs_training"] is True


def test_positive_recorder_does_not_change_tracker_state(tmp_path):
    """Confirm that enabling PositiveRecorder does not change StateTracker fingerprint."""
    redteam_file = tmp_path / "redteam.txt"
    # Create redteam file matching two events in synthetic stream
    redteam_file.write_text("691230,U3@DOM1,C100,C400\n1036820,U3@DOM1,C100,C400\n")

    stream = _make_sample_stream()

    # Pass 1: Tracker alone
    t1 = StateTracker()
    for t, u, s, c in stream:
        t1.observe(t, u, s, c)
    t1.finish()
    fp1 = t1.fingerprint()

    # Pass 2: Tracker + PositiveRecorder
    t2 = StateTracker()
    rec = PositiveRecorder(str(redteam_file))
    for t, u, s, c in stream:
        flags = t2.observe(t, u, s, c)
        rec.maybe_record(t, u, s, c, flags)
    t2.finish()
    fp2 = t2.fingerprint()

    assert fp1 == fp2, "PositiveRecorder must not alter StateTracker fingerprint"
    assert len(rec.rows) == 2


def test_zero_event_day_guards():
    """Verify that empty days do not crash daily tie calculation."""
    tracker = StateTracker()
    # Process event on Day 0
    tracker.observe(100, "U1@DOM1", "C1", "C2")
    # Skip to Day 2 (Day 1 has 0 events)
    tracker.observe(2 * DAY + 100, "U1@DOM1", "C1", "C2")
    tracker.finish()

    assert tracker.days[0]["tie"] is not None
    assert tracker.days[1]["rows"] == 0
    assert tracker.days[1]["tie"] is None  # Handled cleanly without ZeroDivisionError


class _ReferenceUnoptimizedTracker(StateTracker):
    """Reference implementation updating all degree structures without novelty guards."""

    def observe(self, t, user, src, dst):
        if t < self._last_t:
            self.out_of_order += 1
        self._last_t = max(self._last_t, t)
        p = 0 if t < T1 else (1 if t < T2 else 2)
        d = t // DAY
        self._enter_part(p)
        if d != self._day_idx:
            self._close_day(self._day_idx)
            self._day_idx = d
            self._day_uh_mult = __import__("collections").Counter()
        u, s, c = self.user_id(user), self.host_id(src), self.host_id(dst)
        BITS = 20
        k_hp = (s << BITS) | c
        k_uh = (u << BITS) | c
        k_ush = (u << BITS) | s
        k_uhs = (u << (2 * BITS)) | (s << BITS) | c

        fz_train = self.frozen_train
        fz_part = self.frozen_part_start[p]

        flags = {
            "novel_hp": k_hp not in self.hp,
            "novel_uh": k_uh not in self.uh,
            "novel_uhs": k_uhs not in self.uhs,
            "novel_user": u not in self.users,
            "novel_dst": c not in self.dsts,
            "novel_src": s not in self.srcs,
            "self_loop": s == c,
            "novel_hp_vs_training": (k_hp not in fz_train[0]) if fz_train else None,
            "novel_uh_vs_training": (k_uh not in fz_train[1]) if fz_train else None,
            "novel_hp_vs_part_start": (k_hp not in fz_part[0]) if fz_part else None,
            "novel_uh_vs_part_start": (k_uh not in fz_part[1]) if fz_part else None,
            "novel_hp_vs_frozen": (k_hp not in fz_part[0]) if fz_part else None,
            "novel_uh_vs_frozen": (k_uh not in fz_part[1]) if fz_part else None,
        }

        # Unoptimized reference: add to all collections on every row
        self.hp.add(k_hp)
        self.uh.add(k_uh)
        self.uhs.add(k_uhs)
        self.ush.add(k_ush)
        self.users.add(u)
        self.srcs.add(s)
        self.dsts.add(c)
        self.r1_out[u].add(c)
        self.r1_in[c].add(u)
        self.r2_out[u].add(s)
        self.r2_in[s].add(u)
        self.r3_out[s].add(c)
        self.r3_in[c].add(s)
        self.uh_srcs[k_uh].add(s)
        self.hp_users[k_hp].add(u)

        self.ev_user[u] += 1
        self.ev_src[s] += 1
        self.ev_dst[c] += 1
        self.rows[p] += 1
        self.part_hp[p].add(k_hp)
        self.part_uh[p].add(k_uh)
        if flags["self_loop"]:
            self.self_loops[p] += 1

        u_class = classify_account(user)
        self.account_class[p][u_class] += 1

        if 0 <= d < 15:
            day = self.days[d]
            day["rows"] += 1
            day["novel_hp"] += flags["novel_hp"]
            day["novel_uh"] += flags["novel_uh"]
            day["novel_uhs"] += flags["novel_uhs"]
            day["novel_user"] += flags["novel_user"]
            day["novel_dst"] += flags["novel_dst"]
            day["self_loops"] += flags["self_loop"]
            day["src"].add(s)
            day["dst"].add(c)
            day["user"].add(u)
            day["uh"].add(k_uh)
            self._day_uh_mult[k_uh] += 1

        return flags


def test_optimized_vs_reference_tracker_equivalence():
    """Verify that optimized tracker produces identical state, snapshots, and fingerprint."""
    ref = _ReferenceUnoptimizedTracker()
    opt = StateTracker()

    import random
    rng = random.Random(42)
    users = [f"U{i}@DOM1" for i in range(1, 15)] + [f"C{i}$@DOM1" for i in range(1, 10)]
    hosts = [f"C{i}" for i in range(1, 20)]

    # Generate 1500 events spanning train, val, test
    t = 100
    for _ in range(1500):
        t += rng.randint(0, 1000)
        u = rng.choice(users)
        s = rng.choice(hosts)
        c = rng.choice(hosts)
        flags_ref = ref.observe(t, u, s, c)
        flags_opt = opt.observe(t, u, s, c)
        assert flags_ref == flags_opt

    ref.finish()
    opt.finish()

    assert ref.fingerprint() == opt.fingerprint()
    assert ref.hp == opt.hp
    assert ref.uh == opt.uh
    assert ref.uhs == opt.uhs
    assert ref.ush == opt.ush
    assert ref.users == opt.users
    assert ref.srcs == opt.srcs
    assert ref.dsts == opt.dsts
    assert ref.snapshots == opt.snapshots

