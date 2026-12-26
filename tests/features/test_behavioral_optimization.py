"""Regression and equivalence tests for optimized BehavioralExtractor and state restore."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphsentinel.features.behavioral import StreamingBehavioralExtractor
from graphsentinel.schema.events import AuthEvent


def _make_auth(
    time: int,
    src_user: str = "U1",
    src_comp: str = "C1",
    dst_comp: str = "C2",
    orientation: str = "LogOn",
    result: str = "Success",
) -> AuthEvent:
    return AuthEvent(
        time=time,
        src_user=src_user,
        dst_user=src_user,
        src_computer=src_comp,
        dst_computer=dst_comp,
        auth_type="Kerberos",
        logon_type="Network",
        orientation=orientation,
        result=result,
    )


def test_exact_1h_and_24h_boundaries_repeated_timestamps_and_idle_gaps() -> None:
    """Optimized O(1) 1h queues must match brute-force count_window() at every boundary."""
    ext = StreamingBehavioralExtractor()
    # Events around exact 3600s and 86400s boundaries, repeated timestamps, and multi-day idle gap
    timestamps = [
        100,
        100,
        100,  # repeated timestamp
        200,
        3700,  # exactly t - 3600 == 100 (inclusive!)
        3701,  # t - 3600 == 101 -> excludes t=100, keeps t=200 & t=3700
        86500,  # t - 86400 == 100 (inclusive of t=100!)
        86501,  # t - 86400 == 101 -> excludes t=100
        500_000,  # long idle gap (> 4 days)
        500_000,
        503_600,
        503_601,
    ]
    results = ["Fail" if i % 2 == 0 else "Success" for i in range(len(timestamps))]

    for t, res in zip(timestamps, results, strict=True):
        ev = _make_auth(time=t, src_user="U_BOUND", src_comp="C_S", dst_comp="C_D", result=res)
        u_prof = ext._user_profiles.get("U_BOUND")
        if u_prof is not None:
            u_prof.prune_windows(t)
            expected_u_1h = u_prof.count_window(u_prof.auth_timestamps, 3600, t)
            expected_u_fail_1h = u_prof.count_window(u_prof.fail_timestamps, 3600, t)
        else:
            expected_u_1h = 0
            expected_u_fail_1h = 0

        src_prof = ext._src_host_profiles.get("C_S")
        expected_src_1h = src_prof.count_window(3600, t) if src_prof is not None else 0

        dst_prof = ext._dst_host_profiles.get("C_D")
        expected_dst_1h = dst_prof.count_window(3600, t) if dst_prof is not None else 0

        feats = ext.extract_and_update(ev)
        assert feats.user_auth_count_1h == expected_u_1h
        assert feats.user_fail_count_1h == expected_u_fail_1h
        assert feats.src_host_auth_count_1h == expected_src_1h
        assert feats.dst_host_auth_count_1h == expected_dst_1h


def test_periodic_prune_all_preserves_exact_features() -> None:
    """Periodic global pruning across dormant profiles must produce bit-identical features."""
    events = [
        _make_auth(100, src_user="U_DORMANT", src_comp="C1", dst_comp="C2", result="Fail"),
        _make_auth(200, src_user="U_DORMANT", src_comp="C1", dst_comp="C2", result="Success"),
    ]
    for i in range(40):
        t = 1000 + i * 3000
        events.append(
            _make_auth(
                t,
                src_user=f"U_{i % 3}",
                src_comp=f"C_{i % 2}",
                dst_comp=f"D_{i % 4}",
                result="Fail" if i % 3 == 0 else "Success",
            )
        )
    events.append(_make_auth(200_000, src_user="U_DORMANT", src_comp="C1", dst_comp="C2"))

    ext_no_prune = StreamingBehavioralExtractor(prune_interval=0)
    ext_frequent_prune = StreamingBehavioralExtractor(prune_interval=5)

    vecs_a = [ext_no_prune.extract_and_update(ev).to_feature_vector() for ev in events]
    vecs_b = [ext_frequent_prune.extract_and_update(ev).to_feature_vector() for ev in events]

    for va, vb in zip(vecs_a, vecs_b, strict=True):
        assert np.array_equal(va, vb)


def test_extractor_save_and_restore_matches_uninterrupted(tmp_path: Path) -> None:
    """Saving and restoring extractor state mid-stream produces bit-exact downstream features."""
    events = []
    for i in range(60):
        t = 1000 + i * 2500 if i < 30 else 691_200 + (i - 30) * 1800
        events.append(
            _make_auth(
                time=t,
                src_user=f"U_{i % 5}",
                src_comp=f"C_{i % 4}",
                dst_comp=f"D_{i % 6}",
                orientation="LogOff" if i % 7 == 0 else "LogOn",
                result="Fail" if i % 4 == 0 else "Success",
            )
        )

    # Uninterrupted reference extraction
    ext_ref = StreamingBehavioralExtractor()
    ref_vectors = [ext_ref.extract_and_update(ev).to_feature_vector() for ev in events]

    # Interrupted extraction: process train prefix (< 691200), save, reload, process rest
    ext_split = StreamingBehavioralExtractor()
    split_vectors: list[np.ndarray] = []
    for ev in events[:30]:
        split_vectors.append(ext_split.extract_and_update(ev).to_feature_vector())

    state_path = tmp_path / "extractor_state.pkl"
    ext_split.save_state(state_path, metadata={"partition": "train", "rows": 30})

    ext_restored, meta = StreamingBehavioralExtractor.load_state(state_path)
    assert meta["partition"] == "train"
    assert meta["rows"] == 30

    for ev in events[30:]:
        split_vectors.append(ext_restored.extract_and_update(ev).to_feature_vector())

    assert len(ref_vectors) == len(split_vectors)
    for v_ref, v_res in zip(ref_vectors, split_vectors, strict=True):
        assert np.array_equal(v_ref, v_res)
