"""Unit tests for candidate pool profiling and edge novelty tracking (S1-S10)."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.evaluation.candidate_analysis import (  # noqa: E402
    classify_user,
    generate_markdown_report,
    run_candidate_analysis,
)


def _make_red_gz(path: Path, lines: list[str]) -> Path:
    gz_path = path / "redteam.txt.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)
    return gz_path


def _make_auth_gz(path: Path, lines: list[str]) -> Path:
    gz_path = path / "auth.txt.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)
    return gz_path


def test_s1_day_bucketing(tmp_path: Path) -> None:
    """S1: Times 10, 20 (day 0) and 90000 (day 1) bucket into ALL rows {0: 2, 1: 1}."""
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "10,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "20,U2@D,U2@D,C1,C3,NTLM,Network,LogOn,Success",
            "90000,U3@D,U3@D,C2,C4,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    assert res.total_rows_scanned == 3
    assert res.pool_metrics["ALL"][0].rows == 2
    assert res.pool_metrics["ALL"][1].rows == 1


def test_s2_pool_partitioning(tmp_path: Path) -> None:
    """S2: Orientations LogOn, LogOff, LogOn on day 0 -> LOGON rows 2, ALL rows 3."""
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "10,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "20,U1@D,U1@D,C1,C2,NTLM,Network,LogOff,Success",
            "30,U2@D,U2@D,C1,C3,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    assert res.pool_metrics["LOGON"][0].rows == 2
    assert res.pool_metrics["ALL"][0].rows == 3


def test_s3_host_pair_novelty_independence(tmp_path: Path) -> None:
    """S3: Novelty HOST_PAIR in LOGON: (A->B), (A->B), (A->C) -> novel rows 2.

    A LogOff row of A->B prior to the first LogOn does not spoil novelty in LOGON.
    """
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "10,U1@D,U1@D,C1,C2,NTLM,Network,LogOff,Success",  # ALL sees C1->C2, LOGON does not
            "20,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",   # First LOGON C1->C2: novel in LOGON
            "30,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",   # Second LOGON C1->C2: non-novel
            "40,U1@D,U1@D,C1,C3,NTLM,Network,LogOn,Success",   # First LOGON C1->C3: novel in LOGON
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    # In LOGON: 3 total rows, 2 novel host pairs (C1->C2, C1->C3)
    assert res.pool_metrics["LOGON"][0].rows == 3
    assert res.pool_metrics["LOGON"][0].novel_host_pair_rows == 2

    # In ALL: 4 total rows, 2 novel host pairs (Row 1 seen C1->C2, Row 4 seen C1->C3)
    assert res.pool_metrics["ALL"][0].rows == 4
    assert res.pool_metrics["ALL"][0].novel_host_pair_rows == 2


def test_s4_user_host_novelty(tmp_path: Path) -> None:
    """S4: Novelty USER_HOST: (U1, B), (U2, B), (U1, B) -> novel 2."""
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "10,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",  # (U1, C2) novel
            "20,U2@D,U2@D,C1,C2,NTLM,Network,LogOn,Success",  # (U2, C2) novel
            "30,U1@D,U1@D,C3,C2,NTLM,Network,LogOn,Success",  # (U1, C2) non-novel
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    assert res.pool_metrics["LOGON"][0].novel_user_host_rows == 2


def test_s5_positive_detection_rule_l1(tmp_path: Path) -> None:
    """S5: Exact match on (time, user, src, dst) is positive; dst_user difference ignored."""
    red_file = _make_red_gz(
        tmp_path,
        [
            "100,U1@D,C1,C2",
            "200,U1@D,C1,C2",
            "300,U1@D,C1,C2",
        ],
    )
    auth_file = _make_auth_gz(
        tmp_path,
        [
            # Matches red 100 on time, src_user, src, dst (dst_user differs): POSITIVE
            "100,U1@D,U99@D,C1,C2,NTLM,Network,LogOn,Success",
            # Red has 200,U1@D,C1,C2 but auth src_user is U2@D: NOT POSITIVE
            "200,U2@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            # Matches red 300 exactly: POSITIVE
            "300,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    assert res.pool_metrics["LOGON"][0].positive_rows == 2
    assert res.pool_metrics["ALL"][0].positive_rows == 2


def test_s6_positive_novelty_tracking(tmp_path: Path) -> None:
    """S6: Positive whose HOST_PAIR appeared earlier is non-novel; otherwise novel."""
    red_file = _make_red_gz(
        tmp_path,
        [
            "100,U1@D,C1,C2",
            "200,U1@D,C1,C2",
            "300,U2@D,C1,C3",
        ],
    )
    auth_file = _make_auth_gz(
        tmp_path,
        [
            # Pos 1: C1->C2 first appearance -> novel positive
            "100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            # Pos 2: C1->C2 repeated -> non-novel positive
            "200,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            # Pos 3: C1->C3 first appearance -> novel positive
            "300,U2@D,U2@D,C1,C3,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    m = res.pool_metrics["LOGON"][0]
    assert m.positive_rows == 3
    assert m.novel_positives_host_pair == 2
    assert m.non_novel_positives_host_pair == 1


def test_s7_exclusive_end_boundary(tmp_path: Path) -> None:
    """S7: end_time=100 stops at 99; row at 100 is not scanned."""
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "99,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "100,U2@D,U2@D,C1,C3,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=100)

    assert res.total_rows_scanned == 1
    assert res.last_time_scanned == 99


def test_s8_out_of_order_time_raises_error(tmp_path: Path) -> None:
    """S8: Decreasing timestamps trigger ValueError."""
    red_file = _make_red_gz(tmp_path, [])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "50,U2@D,U2@D,C1,C3,NTLM,Network,LogOn,Success",
        ],
    )
    with pytest.raises(ValueError, match="Out-of-order auth record"):
        run_candidate_analysis(auth_file, red_file, end_time=1296000)


def test_s9_user_classification(tmp_path: Path) -> None:
    """S9: classify_user accurately parses ANONYMOUS, MACHINE, USER, and OTHER."""
    assert classify_user("ANONYMOUS LOGON@C1") == "ANONYMOUS"
    assert classify_user("C101$@DOM1") == "MACHINE"
    assert classify_user("U748@DOM1") == "USER"
    assert classify_user("svc-x@DOM1") == "OTHER"

    # Also test aggregation in run_candidate_analysis
    red_file = _make_red_gz(tmp_path, ["10,U748@DOM1,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "10,U748@DOM1,U748@DOM1,C1,C2,NTLM,Network,LogOn,Success",
            "20,C101$@DOM1,C101$@DOM1,C1,C2,NTLM,Network,LogOn,Success",
            "30,ANONYMOUS LOGON@C1,ANONYMOUS LOGON@C1,C1,C2,NTLM,Network,LogOn,Success",
            "40,svc-x@DOM1,svc-x@DOM1,C1,C2,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)
    assert res.user_classes_logon == {
        "ANONYMOUS": 1,
        "MACHINE": 1,
        "USER": 1,
        "OTHER": 1,
    }
    assert res.user_classes_positive == {
        "ANONYMOUS": 0,
        "MACHINE": 0,
        "USER": 1,
        "OTHER": 0,
    }


def test_s10_red_team_source_host_profiling(tmp_path: Path) -> None:
    """S10: Profiling for Red Team host C17693 captures distinct dst, novel edges, and pos."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C17693,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1@D,U1@D,C17693,C2,NTLM,Network,LogOn,Success",
            "200,U1@D,U1@D,C17693,C3,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_candidate_analysis(auth_file, red_file, end_time=1296000)

    assert "C17693" in res.red_team_source_metrics
    rh = res.red_team_source_metrics["C17693"][0]
    assert rh.rows == 2
    assert rh.distinct_dst_computers == 2
    assert rh.novel_host_pair_rows == 2
    assert rh.positive_rows == 1

    # Verify Markdown generation succeeds without error and contains mandatory closing notice
    md = generate_markdown_report(res)
    assert "No split or model recommendation is made in this document." in md
