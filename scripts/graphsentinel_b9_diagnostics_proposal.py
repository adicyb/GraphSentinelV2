#!/usr/bin/env python3
"""
GraphSentinel B9 label-free graph diagnostics  --  PROPOSAL, NOT PART OF THE REPOSITORY.

Purpose
-------
Compare HOST->HOST (R3) and USER->HOST (R1) graph definitions on the D4 window
without building any model.  Reports, per D4 partition:
  1. positive-event novelty under both definitions (evaluation-side statistic),
  2. graph size, 3. degree concentration, 4. typed-edge statistics,
  plus per-day first-seen-edge alert load and tie structure.

Label hygiene (the point of the design)
---------------------------------------
* `StateTracker` never sees labels.  Its state is a pure function of the auth stream.
* `PositiveRecorder` is evaluation-only.  It reads the Red Team file, and only
  *records* the flags the tracker already computed for matched events.  It cannot
  alter tracker state.  `tracker.fingerprint()` is identical with or without it
  (asserted in the test-suite).
* Event-level unit is preserved: one record per authentication event.
* D4 boundaries are hard-coded and must not be edited.

Conventions (declare before use)
--------------------------------
* "Earlier" means earlier in file order; the file is time-sorted.  Events sharing a
  timestamp are ordered by file order, so the first occurrence is novel and later
  ones are not.  Novelty is computed BEFORE the event updates state.
* R1 key = (src_user, dst_computer); R2 key = (src_user, src_computer);
  R3 key = (src_computer, dst_computer); R1S key = (src_user, src_computer, dst_computer).
  The user field is `source_user` (Rule L1).  Whether Candidate_Analysis.md used
  source_user or destination_user for its (user, dst) counts is NOT stated there;
  use --check-candidate-analysis to see which reproduces its numbers.
* Pool: LogOn (orientation == "LogOn", the C1 LOGON pool) or all rows.
* Self-loops (src == dst) are kept by default and reported separately.

Not implemented here: any model, any fusion, any change to the repository.
"""

import argparse
import gzip
import json
import math
import os
import resource
import sys
import time
from collections import Counter, defaultdict

# ---- D4 (authoritative; do not edit) -------------------------------------------------
T1 = 691_200  # Train [0, T1)
T2 = 1_036_800  # Validation [T1, T2)
T_END = 1_296_000  # Test [T2, T_END)
DAY = 86_400
PART_NAMES = ("train", "validation", "test")
N_DAYS = 15
BITS = 20
LIM = 1 << BITS

# ---- Expected values transcribed from Candidate_Analysis.md (LOGON pool) ---------------
EXPECTED_LOGON_ROWS = [
    6637647,
    7457563,
    6577851,
    5774143,
    5746985,
    7823065,
    8127087,
    8145913,
    8128401,
    7720842,
    6080680,
    6006715,
    8419924,
    8822507,
    8530475,
]
EXPECTED_NOVEL_HP = [
    100967,
    20590,
    8117,
    2288,
    1500,
    19574,
    8612,
    5795,
    5257,
    21187,
    650,
    416,
    7973,
    4656,
    11251,
]
EXPECTED_NOVEL_UH = [
    142961,
    35806,
    14557,
    4240,
    2937,
    31148,
    14244,
    9430,
    7750,
    22679,
    1116,
    632,
    9500,
    5820,
    16094,
]
EXPECTED_POS = [0, 10, 15, 0, 0, 21, 3, 1, 261, 5, 0, 0, 207, 75, 25]
EXPECTED_NOVEL_POS_HP = [0, 10, 4, 0, 0, 4, 0, 0, 150, 0, 0, 0, 52, 22, 6]


def part_of(t):
    return 0 if t < T1 else (1 if t < T2 else 2)


def open_text(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, "rt", encoding="utf-8", newline="")


def classify_account(name):
    """Canonical user classification matching Candidate_Analysis.md / candidate_analysis.py."""
    user_part = name.split("@", 1)[0]
    if user_part == "ANONYMOUS LOGON":
        return "ANONYMOUS"
    if user_part.endswith("$"):
        return "MACHINE"
    if user_part.startswith("U") and user_part[1:].isdigit():
        return "USER"
    return "OTHER"


class Interner:
    def __init__(self):
        self.ids = {}

    def __call__(self, s):
        v = self.ids.get(s)
        if v is None:
            v = len(self.ids)
            if v >= LIM:
                raise OverflowError("more than 2^20 distinct entities")
            self.ids[s] = v
        return v

    def __len__(self):
        return len(self.ids)


def summarize(values):
    """Distribution + concentration summary of non-negative ints."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    xs = sorted(values)
    tot = sum(xs)

    def pct(p):
        k = max(0, min(n - 1, math.ceil(p / 100.0 * n) - 1))
        return xs[k]

    def top_share(k):
        k = max(1, min(n, k))
        return (sum(xs[-k:]) / tot) if tot else 0.0

    cum = sum((i + 1) * x for i, x in enumerate(xs))
    gini = (2.0 * cum / (n * tot) - (n + 1.0) / n) if tot else 0.0
    return {
        "n": n,
        "sum": tot,
        "mean": tot / n,
        "median": pct(50),
        "p90": pct(90),
        "p99": pct(99),
        "p99_9": pct(99.9),
        "max": xs[-1],
        "gini": gini,
        "top1_share": top_share(1),
        "top10_share": top_share(10),
        "top1pct_share": top_share(max(1, n // 100)),
    }


class StateTracker:
    """Label-free.  Streams LOGON/ALL events; returns novelty flags per event."""

    def __init__(self):
        self.user_id, self.host_id = Interner(), Interner()
        self.hp, self.uh, self.uhs, self.ush = set(), set(), set(), set()  # R3, R1, R1S, R2
        self.users, self.srcs, self.dsts = set(), set(), set()
        self.r1_out, self.r1_in = defaultdict(set), defaultdict(set)  # user->dst, dst->user
        self.r2_out, self.r2_in = defaultdict(set), defaultdict(set)  # user->src, src->user
        self.r3_out, self.r3_in = defaultdict(set), defaultdict(set)  # src->dst, dst->src
        self.uh_srcs = defaultdict(set)  # (user,dst) -> {src}
        self.hp_users = defaultdict(set)  # (src,dst)  -> {user}
        self.ev_user, self.ev_src, self.ev_dst = Counter(), Counter(), Counter()
        self.rows = [0, 0, 0]
        self.self_loops = [0, 0, 0]
        self.account_class = [Counter(), Counter(), Counter()]
        self.part_hp = [set(), set(), set()]
        self.part_uh = [set(), set(), set()]
        self.frozen_train = None  # (hp, uh) captured strictly at end of Train (T1)
        self.frozen_part_start = [None, None, None]  # (hp, uh) at start of each partition
        self.frozen = self.frozen_part_start  # Backward-compatible alias
        self.user_class_cache = {}  # u_id -> canonical account class string
        self._cur_part = 0
        self.days = [self._new_day() for _ in range(N_DAYS)]
        self._day_uh_mult = None
        self._day_idx = -1
        self.out_of_order = 0
        self._last_t = -1
        self.snapshots = {}

    @staticmethod
    def _new_day():
        return {
            "rows": 0,
            "novel_hp": 0,
            "novel_uh": 0,
            "novel_uhs": 0,
            "novel_user": 0,
            "novel_dst": 0,
            "self_loops": 0,
            "src": set(),
            "dst": set(),
            "user": set(),
            "uh": set(),
            "tie": None,
        }

    # ----- snapshots ------------------------------------------------------------------
    def _snapshot(self, label):
        def deg(m):
            return [len(v) for v in m.values()]

        self.snapshots[label] = {
            "nodes": {
                "users": len(self.users),
                "src_hosts": len(self.srcs),
                "dst_hosts": len(self.dsts),
                "hosts_union": len(self.srcs | self.dsts),
            },
            "edges": {
                "R1_user_dst": len(self.uh),
                "R2_user_src": len(self.ush),
                "R3_src_dst": len(self.hp),
                "R1S_user_src_dst": len(self.uhs),
            },
            "degree": {
                "R1_user_out_distinct_dst": summarize(deg(self.r1_out)),
                "R1_dst_in_distinct_users": summarize(deg(self.r1_in)),
                "R2_user_out_distinct_src": summarize(deg(self.r2_out)),
                "R2_src_in_distinct_users": summarize(deg(self.r2_in)),
                "R3_src_out_distinct_dst": summarize(deg(self.r3_out)),
                "R3_dst_in_distinct_src": summarize(deg(self.r3_in)),
            },
            "strength_events": {
                "per_user": summarize(list(self.ev_user.values())),
                "per_src_host": summarize(list(self.ev_src.values())),
                "per_dst_host": summarize(list(self.ev_dst.values())),
            },
            "typed": self._typed_stats(),
        }

    def _typed_stats(self):
        hp = self.hp
        recip = sum(1 for k in hp if ((k & (LIM - 1)) << BITS | (k >> BITS)) in hp)
        loops = sum(1 for k in hp if (k >> BITS) == (k & (LIM - 1)))
        multi_src = sum(1 for v in self.uh_srcs.values() if len(v) > 1)
        hp_users_sizes = [len(v) for v in self.hp_users.values()]
        return {
            "R3_reciprocity_share": (recip / len(hp)) if hp else 0.0,
            "R3_self_loop_pairs": loops,
            "R1_edges_per_R3_pair": (len(self.uh) / len(hp)) if hp else 0.0,
            "R1_edges_seen_from_multiple_src_hosts_share": (multi_src / len(self.uh))
            if self.uh
            else 0.0,
            "R3_pairs_used_by_exactly_one_user_share": (
                sum(1 for x in hp_users_sizes if x == 1) / len(hp_users_sizes)
            )
            if hp_users_sizes
            else 0.0,
            "R3_users_per_pair": summarize(hp_users_sizes),
        }

    # ----- day / partition bookkeeping --------------------------------------------------
    def _close_day(self, d):
        if d < 0 or d >= N_DAYS:
            return
        day = self.days[d]
        mult = self._day_uh_mult
        if mult:
            vals = list(mult.values())
            n_ev = sum(vals)
            if vals and n_ev > 0:
                day["tie"] = {
                    "distinct_R1_pairs": len(vals),
                    "events": n_ev,
                    "share_events_in_pairs_seen_ge2": sum(v for v in vals if v >= 2) / n_ev,
                    "max_multiplicity": max(vals),
                    "multiplicity": summarize(vals),
                }
            else:
                day["tie"] = None
        else:
            day["tie"] = None
        self._day_uh_mult = None

    def _enter_part(self, p):
        if p == self._cur_part:
            return
        self._snapshot("end_of_" + PART_NAMES[self._cur_part])
        # Freeze training topology strictly at T1 transition
        if self._cur_part == 0 and self.frozen_train is None:
            self.frozen_train = (set(self.hp), set(self.uh))
        for q in range(self._cur_part + 1, p + 1):
            self.frozen_part_start[q] = (set(self.hp), set(self.uh))
        self._cur_part = p

    # ----- main entry ------------------------------------------------------------------
    def observe(self, t, user, src, dst):
        """Return a dict of novelty flags (computed BEFORE state update); update state."""
        if t < self._last_t:
            self.out_of_order += 1
        self._last_t = max(self._last_t, t)
        p = part_of(t)
        d = t // DAY
        self._enter_part(p)
        if d != self._day_idx:
            self._close_day(self._day_idx)
            self._day_idx = d
            self._day_uh_mult = Counter()
        u, s, c = self.user_id(user), self.host_id(src), self.host_id(dst)
        k_hp = (s << BITS) | c
        k_uh = (u << BITS) | c
        k_ush = (u << BITS) | s
        k_uhs = (u << (2 * BITS)) | (s << BITS) | c

        fz_train = self.frozen_train
        fz_part = self.frozen_part_start[p]

        flags = {
            # 1. Cumulative streaming novelty (unseen in stream prior to this event)
            "novel_hp": k_hp not in self.hp,
            "novel_uh": k_uh not in self.uh,
            "novel_uhs": k_uhs not in self.uhs,
            "novel_user": u not in self.users,
            "novel_dst": c not in self.dsts,
            "novel_src": s not in self.srcs,
            "self_loop": s == c,
            # 2. Frozen-training novelty (absent from end-of-training topology)
            "novel_hp_vs_training": (k_hp not in fz_train[0]) if fz_train else None,
            "novel_uh_vs_training": (k_uh not in fz_train[1]) if fz_train else None,
            # 3. Partition-start novelty (absent at beginning of current partition)
            "novel_hp_vs_part_start": (k_hp not in fz_part[0]) if fz_part else None,
            "novel_uh_vs_part_start": (k_uh not in fz_part[1]) if fz_part else None,
            # Backward-compatible alias
            "novel_hp_vs_frozen": (k_hp not in fz_part[0]) if fz_part else None,
            "novel_uh_vs_frozen": (k_uh not in fz_part[1]) if fz_part else None,
        }

        # ---- state update (label-free, guarded by novelty for high throughput) ----
        if flags["novel_hp"]:
            self.hp.add(k_hp)
            self.r3_out[s].add(c)
            self.r3_in[c].add(s)
        if flags["novel_uh"]:
            self.uh.add(k_uh)
            self.r1_out[u].add(c)
            self.r1_in[c].add(u)
        if flags["novel_uhs"]:
            self.uhs.add(k_uhs)
            self.uh_srcs[k_uh].add(s)
            self.hp_users[k_hp].add(u)
        if flags["novel_user"]:
            self.users.add(u)
        if flags["novel_src"]:
            self.srcs.add(s)
        if flags["novel_dst"]:
            self.dsts.add(c)
        if k_ush not in self.ush:
            self.ush.add(k_ush)
            self.r2_out[u].add(s)
            self.r2_in[s].add(u)

        self.ev_user[u] += 1
        self.ev_src[s] += 1
        self.ev_dst[c] += 1
        self.rows[p] += 1
        self.part_hp[p].add(k_hp)
        self.part_uh[p].add(k_uh)
        if flags["self_loop"]:
            self.self_loops[p] += 1

        # Cached account classification
        u_class = self.user_class_cache.get(u)
        if u_class is None:
            u_class = classify_account(user)
            self.user_class_cache[u] = u_class
        self.account_class[p][u_class] += 1

        if 0 <= d < N_DAYS:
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

    def finish(self):
        self._close_day(self._day_idx)
        self._snapshot("end_of_" + PART_NAMES[self._cur_part])
        self._snapshot("end_of_window")

    def fingerprint(self):
        """Order-independent digest of tracker state (used to prove label independence)."""
        import hashlib

        h = hashlib.sha256()
        for name in ("hp", "uh", "uhs", "ush", "users", "srcs", "dsts"):
            h.update(name.encode())
            h.update(repr(sorted(getattr(self, name))).encode())
        h.update(repr(self.rows).encode())
        h.update(repr([[d["rows"], d["novel_hp"], d["novel_uh"]] for d in self.days]).encode())
        return h.hexdigest()


class PositiveRecorder:
    """EVALUATION-ONLY.  Records tracker flags for events whose key is a Red Team key."""

    def __init__(self, redteam_path):
        self.keys = set()
        self.times = set()
        with open_text(redteam_path) as fh:
            for line in fh:
                f = line.rstrip("\r\n").split(",")
                if len(f) != 4:
                    continue
                t = int(f[0])
                self.keys.add((t, f[1], f[2], f[3]))
                self.times.add(t)
        self.rows = []

    def maybe_record(self, t, user, src, dst, flags):
        if t in self.times and (t, user, src, dst) in self.keys:  # Rule L1, tolerance 0
            self.rows.append(
                {
                    "t": t,
                    "day": t // DAY,
                    "part": part_of(t),
                    "user": user,
                    "src": src,
                    "dst": dst,
                    "class": classify_account(user),
                    **flags,
                }
            )

    def summary(self):
        out = {"n_rows": len(self.rows), "by_partition": {}}
        for p, name in enumerate(PART_NAMES):
            rs = [r for r in self.rows if r["part"] == p]
            n = len(rs)
            cell = {"n": n}
            keys_to_track = (
                "novel_hp",
                "novel_uh",
                "novel_uhs",
                "novel_user",
                "novel_dst",
                "novel_src",
                "self_loop",
                "novel_hp_vs_training",
                "novel_uh_vs_training",
                "novel_hp_vs_part_start",
                "novel_uh_vs_part_start",
                "novel_hp_vs_frozen",
                "novel_uh_vs_frozen",
            )
            for key in keys_to_track:
                vals = [r[key] for r in rs if r.get(key) is not None]
                cell[key] = sum(1 for v in vals if v)
                cell[key + "_share"] = (cell[key] / len(vals)) if vals else None

            # 1. Cumulative Novelty Cross-tabulation
            cell["crosstab_cumulative"] = {
                "novel_both": sum(1 for r in rs if r["novel_hp"] and r["novel_uh"]),
                "hp_only": sum(1 for r in rs if r["novel_hp"] and not r["novel_uh"]),
                "uh_only": sum(1 for r in rs if (not r["novel_hp"]) and r["novel_uh"]),
                "neither": sum(1 for r in rs if (not r["novel_hp"]) and (not r["novel_uh"])),
            }
            cell["crosstab_hp_x_uh"] = cell["crosstab_cumulative"]  # Backward-compatible alias

            # 2. Frozen-Training Novelty Cross-tabulation (relative to Day 0-7 Training topology)
            has_train = any(r.get("novel_hp_vs_training") is not None for r in rs)
            if has_train:
                cell["crosstab_vs_training"] = {
                    "novel_both": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_training") and r.get("novel_uh_vs_training")
                    ),
                    "hp_only": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_training") and not r.get("novel_uh_vs_training")
                    ),
                    "uh_only": sum(
                        1
                        for r in rs
                        if (not r.get("novel_hp_vs_training")) and r.get("novel_uh_vs_training")
                    ),
                    "neither": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_training") is not None
                        and (not r.get("novel_hp_vs_training"))
                        and (not r.get("novel_uh_vs_training"))
                    ),
                }
            else:
                cell["crosstab_vs_training"] = None

            # 3. Partition-Start Novelty Cross-tabulation (relative to start of current partition)
            has_part = any(r.get("novel_hp_vs_part_start") is not None for r in rs)
            if has_part:
                cell["crosstab_vs_part_start"] = {
                    "novel_both": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_part_start") and r.get("novel_uh_vs_part_start")
                    ),
                    "hp_only": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_part_start") and not r.get("novel_uh_vs_part_start")
                    ),
                    "uh_only": sum(
                        1
                        for r in rs
                        if (not r.get("novel_hp_vs_part_start")) and r.get("novel_uh_vs_part_start")
                    ),
                    "neither": sum(
                        1
                        for r in rs
                        if r.get("novel_hp_vs_part_start") is not None
                        and (not r.get("novel_hp_vs_part_start"))
                        and (not r.get("novel_uh_vs_part_start"))
                    ),
                }
            else:
                cell["crosstab_vs_part_start"] = None

            cell["novel_either_hp_or_uh_cumulative"] = sum(
                1 for r in rs if r["novel_hp"] or r["novel_uh"]
            )
            cell["novel_either_hp_or_uh_vs_training"] = (
                sum(1 for r in rs if r.get("novel_hp_vs_training") or r.get("novel_uh_vs_training"))
                if has_train
                else None
            )
            cell["novel_either_hp_or_uh"] = cell["novel_either_hp_or_uh_cumulative"]
            by_src = Counter(r["src"] for r in rs)
            cell["by_source_host"] = dict(by_src)
            cell["by_account_class"] = dict(Counter(r["class"] for r in rs))
            out["by_partition"][name] = cell
        return out


def stream_auth(path, pool, tracker, recorder, max_rows=None):
    """Single pass over auth.  Returns number of rows read."""
    t0 = time.perf_counter()
    n = 0
    with open_text(path) as fh:
        for line in fh:
            f = line.rstrip("\r\n").split(",")
            if len(f) != 9:
                continue
            t = int(f[0])
            if t >= T_END:
                break
            if pool == "logon" and f[7] != "LogOn":
                continue
            user, src, dst = f[1], f[3], f[4]
            flags = tracker.observe(t, user, src, dst)
            if recorder is not None:
                recorder.maybe_record(t, user, src, dst, flags)
            n += 1
            if n % 10_000_000 == 0:
                elapsed = time.perf_counter() - t0
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                rate = n / elapsed if elapsed > 0 else 0
                print(
                    f"[auth] {n:,} rows | elapsed: {elapsed:.1f}s | "
                    f"rate: {rate:,.0f} rows/s | peak RSS: {rss_mb:.1f} MB",
                    flush=True,
                )
            if max_rows and n >= max_rows:
                break
    tracker.finish()
    elapsed = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rate = n / elapsed if elapsed > 0 else 0
    print(
        f"[auth] complete: {n:,} rows in {elapsed:.1f}s ({rate:,.0f} rows/s) | "
        f"peak RSS: {rss_mb:.1f} MB",
        flush=True,
    )
    return n


def stream_flows(path, tracker):
    """Optional R4 module: host-pair cardinalities and overlap with R3.

    Calculated at window-level, per partition.
    """
    t0 = time.perf_counter()
    host = tracker.host_id
    pair_part = [set(), set(), set()]
    per_day = [0] * N_DAYS
    n = 0
    with open_text(path) as fh:
        for line in fh:
            f = line.rstrip("\r\n").split(",")
            if len(f) != 9:
                continue
            t = int(f[0])
            if t >= T_END:
                break
            ids = host.ids
            s, c = ids.get(f[2]), ids.get(f[4])
            if s is None or c is None:
                # host never seen in the auth pass: intern read-only into a side key
                s = ("x", f[2]) if s is None else s
                c = ("x", f[4]) if c is None else c
                key = (s, c)
            else:
                key = (s << BITS) | c
            pair_part[part_of(t)].add(key)
            per_day[t // DAY] += 1
            n += 1
            if n % 10_000_000 == 0:
                elapsed = time.perf_counter() - t0
                print(f"[flows] {n:,} rows | elapsed: {elapsed:.1f}s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"[flows] complete: {n:,} rows in {elapsed:.1f}s", flush=True)
    out = {"flow_rows": n, "flows_per_day": per_day, "by_partition": {}}
    for p, name in enumerate(PART_NAMES):
        ps = pair_part[p]
        in_r3_part = len(ps & tracker.part_hp[p])
        out["by_partition"][name] = {
            "R4_unique_host_pairs": len(ps),
            "R3_unique_host_pairs_active": len(tracker.part_hp[p]),
            "R4_pairs_also_in_R3_same_partition": in_r3_part,
            "share_of_R3_pairs_with_a_flow_same_partition": (in_r3_part / len(tracker.part_hp[p]))
            if tracker.part_hp[p]
            else None,
        }
    return out


def stream_proc(path, tracker):
    """Optional R5/R6 module: process-name relation cardinalities and host/user coverage."""
    t0 = time.perf_counter()
    host = tracker.host_id.ids
    hp_edges, up_edges = [set(), set(), set()], [set(), set(), set()]
    hosts_seen = [set(), set(), set()]
    users_seen = [set(), set(), set()]
    procs = {}
    n = 0
    with open_text(path) as fh:
        for line in fh:
            f = line.rstrip("\r\n").split(",")
            if len(f) != 5:
                continue
            t = int(f[0])
            if t >= T_END:
                break
            p = part_of(t)
            pid = procs.setdefault(f[3], len(procs))
            hp_edges[p].add((f[2], pid))
            up_edges[p].add((f[1], pid))
            hosts_seen[p].add(f[2])
            users_seen[p].add(f[1])
            n += 1
            if n % 10_000_000 == 0:
                elapsed = time.perf_counter() - t0
                print(f"[proc] {n:,} rows | elapsed: {elapsed:.1f}s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"[proc] complete: {n:,} rows in {elapsed:.1f}s", flush=True)
    out = {"proc_rows": n, "distinct_process_names": len(procs), "by_partition": {}}
    for p, name in enumerate(PART_NAMES):
        dst_ids_with_proc = sum(1 for h in hosts_seen[p] if h in host)
        out["by_partition"][name] = {
            "R5_host_process_edges": len(hp_edges[p]),
            "R6_user_process_edges": len(up_edges[p]),
            "hosts_with_proc_events": len(hosts_seen[p]),
            "users_with_proc_events": len(users_seen[p]),
            "proc_hosts_also_seen_in_auth": dst_ids_with_proc,
        }
    return out


def per_day_table(tracker):
    rows = []
    for d, day in enumerate(tracker.days):
        rows.append(
            {
                "day": d,
                "partition": PART_NAMES[part_of(d * DAY)],
                "rows": day["rows"],
                "novel_hp": day["novel_hp"],
                "novel_uh": day["novel_uh"],
                "novel_uhs": day["novel_uhs"],
                "novel_user": day["novel_user"],
                "novel_dst": day["novel_dst"],
                "self_loops": day["self_loops"],
                "distinct_src": len(day["src"]),
                "distinct_dst": len(day["dst"]),
                "distinct_user": len(day["user"]),
                "distinct_user_dst": len(day["uh"]),
                "tie": day["tie"],
            }
        )
    return rows


def check_candidate_analysis(tracker, recorder):
    """Compare with Candidate_Analysis.md (LOGON pool).  Informational, never raises."""
    msgs = []
    for d in range(N_DAYS):
        day = tracker.days[d]
        for name, got, exp in (
            ("rows", day["rows"], EXPECTED_LOGON_ROWS[d]),
            ("novel_hp", day["novel_hp"], EXPECTED_NOVEL_HP[d]),
            ("novel_uh", day["novel_uh"], EXPECTED_NOVEL_UH[d]),
        ):
            if got != exp:
                msgs.append(f"day {d}: {name} got {got} expected {exp}")
    if recorder is not None:
        for d in range(N_DAYS):
            rs = [r for r in recorder.rows if r["day"] == d]
            if len(rs) != EXPECTED_POS[d]:
                msgs.append(f"day {d}: positives got {len(rs)} expected {EXPECTED_POS[d]}")
            nv = sum(1 for r in rs if r["novel_hp"])
            if nv != EXPECTED_NOVEL_POS_HP[d]:
                exp_nv = EXPECTED_NOVEL_POS_HP[d]
                msgs.append(f"day {d}: novel positives (host-pair) got {nv} expected {exp_nv}")
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--auth", required=True)
    ap.add_argument("--redteam", help="evaluation-only; omit to skip positive novelty")
    ap.add_argument("--flows")
    ap.add_argument("--proc")
    ap.add_argument("--pool", choices=("logon", "all"), default="logon")
    ap.add_argument("--out-dir", default="artifacts/analysis")
    ap.add_argument("--max-rows", type=int, default=None, help="debug only")
    ap.add_argument("--check-candidate-analysis", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    tracker = StateTracker()
    recorder = PositiveRecorder(a.redteam) if a.redteam else None
    n = stream_auth(a.auth, a.pool, tracker, recorder, a.max_rows)
    report = {
        "meta": {
            "pool": a.pool,
            "rows_in_pool_within_window": n,
            "T1": T1,
            "T2": T2,
            "T_END": T_END,
            "out_of_order_rows": tracker.out_of_order,
            "entities": {"users": len(tracker.user_id), "hosts": len(tracker.host_id)},
            "tracker_fingerprint": tracker.fingerprint(),
            "note": "D4 boundaries are authoritative and hard-coded.",
        },
        "per_partition_rows": dict(zip(PART_NAMES, tracker.rows, strict=False)),
        "self_loops_by_partition": dict(zip(PART_NAMES, tracker.self_loops, strict=False)),
        "account_class_by_partition": {
            PART_NAMES[i]: dict(tracker.account_class[i]) for i in range(3)
        },
        "frozen_training_edge_counts": {
            "R3_src_dst_hp": len(tracker.frozen_train[0]) if tracker.frozen_train else 0,
            "R1_user_dst_uh": len(tracker.frozen_train[1]) if tracker.frozen_train else 0,
        },
        "partition_edge_recurrence": {},
        "per_day": per_day_table(tracker),
        "snapshots": tracker.snapshots,
    }
    for p in (1, 2):
        fz_part = tracker.frozen_part_start[p]
        fz_train = tracker.frozen_train
        act_hp, act_uh = tracker.part_hp[p], tracker.part_uh[p]
        report["partition_edge_recurrence"][PART_NAMES[p]] = {
            "R3_active_edges": len(act_hp),
            "R3_active_edges_present_at_partition_start_share": (
                len(act_hp & fz_part[0]) / len(act_hp)
            )
            if act_hp
            else None,
            "R3_active_edges_present_in_training_share": (len(act_hp & fz_train[0]) / len(act_hp))
            if (act_hp and fz_train)
            else None,
            "R1_active_edges": len(act_uh),
            "R1_active_edges_present_at_partition_start_share": (
                len(act_uh & fz_part[1]) / len(act_uh)
            )
            if act_uh
            else None,
            "R1_active_edges_present_in_training_share": (len(act_uh & fz_train[1]) / len(act_uh))
            if (act_uh and fz_train)
            else None,
        }
    if recorder is not None:
        report["positives"] = recorder.summary()
        report["positives_rows"] = recorder.rows
    if a.flows:
        report["flows_R4"] = stream_flows(a.flows, tracker)
    if a.proc:
        report["proc_R5_R6"] = stream_proc(a.proc, tracker)
    if a.check_candidate_analysis:
        report["candidate_analysis_check"] = check_candidate_analysis(tracker, recorder)
    with open(os.path.join(a.out_dir, "b9_diagnostics.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(f"done: {n} rows; wrote {os.path.join(a.out_dir, 'b9_diagnostics.json')}")
    if a.check_candidate_analysis:
        msgs = report["candidate_analysis_check"]
        print("candidate-analysis check:", "all matched" if not msgs else f"{len(msgs)} mismatches")
        for m in msgs[:40]:
            print("  ", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
