"""Unit tests for Red Team ground truth to authentication telemetry join (J1-J9)."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graphsentinel.evaluation.redteam_auth_join import run_join  # noqa: E402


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


def test_j1_user_mapping_variants(tmp_path: Path) -> None:
    """J1: U_SRC tol 0 matches; U_DST tol 0 does not match; U_NONE tol 0 matches."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        ["100,U1@D,U9@D,C1,C2,NTLM,Network,LogOn,Success"],
    )
    res = run_join(auth_file, red_file, tolerances=[0])

    assert res.match_matrix["U_SRC"][0]["matched_keys"] == 1
    assert res.match_matrix["U_SRC"][0]["matched_auth_rows"] == 1
    assert res.match_matrix["U_DST"][0]["matched_keys"] == 0
    assert res.match_matrix["U_DST"][0]["matched_auth_rows"] == 0
    assert res.match_matrix["U_NONE"][0]["matched_keys"] == 1
    assert res.match_matrix["U_NONE"][0]["matched_auth_rows"] == 1


def test_j2_multiple_auth_rows_per_key(tmp_path: Path) -> None:
    """J2: Two auth rows matching same key yields matches-per-key=2 and orientation counts."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "100,U1@D,U1@D,C1,C2,NTLM,Network,TGS,Success",
        ],
    )
    res = run_join(auth_file, red_file, tolerances=[0])

    assert res.main_matches_per_key_distribution["2-5"] == 1
    assert res.main_matches_per_key_distribution["1"] == 0
    assert res.main_matched_orientations == {"LogOn": 1, "TGS": 1}


def test_j3_tolerance_boundary(tmp_path: Path) -> None:
    """J3: Auth row at time 101 with red key at 100: tol 0 unmatched; tol 1 matched."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        ["101,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success"],
    )
    res = run_join(auth_file, red_file, tolerances=[0, 1])

    assert res.match_matrix["U_SRC"][0]["matched_keys"] == 0
    assert res.match_matrix["U_SRC"][1]["matched_keys"] == 1


def test_j4_zero_match_keys_list(tmp_path: Path) -> None:
    """J4: Unmatched key appears in the zero match keys list with all fields."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        ["100,U9@D,U9@D,C9,C9,NTLM,Network,LogOn,Success"],
    )
    res = run_join(auth_file, red_file, tolerances=[0])

    assert len(res.main_zero_match_keys) == 1
    unmatched = res.main_zero_match_keys[0]
    assert unmatched["time"] == 100
    assert unmatched["user"] == "U1@D"
    assert unmatched["src"] == "C1"
    assert unmatched["dst"] == "C2"
    assert unmatched["line_no"] == 1


def test_j5_early_stopping(tmp_path: Path) -> None:
    """J5: Early stop: max_t=100, max_tol=60 -> auth row at 200 is not scanned (rows_scanned=1)."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "200,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "10000,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_join(auth_file, red_file, tolerances=[0, 60])

    assert res.rows_scanned == 1
    assert res.last_time_scanned == 100


def test_j6_out_of_order_guard(tmp_path: Path) -> None:
    """J6: Out-of-order auth records (100 then 50) raises ValueError."""
    red_file = _make_red_gz(tmp_path, ["100,U1@D,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
            "50,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success",
        ],
    )
    with pytest.raises(ValueError, match="Out-of-order auth record"):
        run_join(auth_file, red_file)


def test_j7_deduplication_first(tmp_path: Path) -> None:
    """J7: Three identical Red Team rows count as ONE unique key."""
    red_file = _make_red_gz(
        tmp_path,
        [
            "100,U1@D,C1,C2",
            "100,U1@D,C1,C2",
            "100,U1@D,C1,C2",
        ],
    )
    auth_file = _make_auth_gz(
        tmp_path,
        ["100,U1@D,U1@D,C1,C2,NTLM,Network,LogOn,Success"],
    )
    res = run_join(auth_file, red_file, tolerances=[0])

    assert res.total_unique_red_keys == 1
    assert res.match_matrix["U_SRC"][0]["matched_keys"] == 1


def test_j8_label_ambiguity_quantification(tmp_path: Path) -> None:
    """J8: Ambiguity count: same (time,src,dst), two auth rows with different users."""
    red_file = _make_red_gz(tmp_path, ["100,U1,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        [
            "100,U1,U9,C1,C2,NTLM,Network,LogOn,Success",
            "100,U2,U9,C1,C2,NTLM,Network,LogOn,Success",
        ],
    )
    res = run_join(auth_file, red_file, tolerances=[0])

    assert res.match_matrix["U_SRC"][0]["matched_auth_rows"] == 1
    assert res.match_matrix["U_NONE"][0]["matched_auth_rows"] == 2
    assert res.ambiguity_count == 1


def test_j9_tolerance_gap_boundary(tmp_path: Path) -> None:
    """J9: Red time 100, auth time 110: tol 10 matches; tol 9 does not."""
    red_file = _make_red_gz(tmp_path, ["100,U1,C1,C2"])
    auth_file = _make_auth_gz(
        tmp_path,
        ["110,U1,U1,C1,C2,NTLM,Network,LogOn,Success"],
    )
    res = run_join(auth_file, red_file, tolerances=[9, 10])

    assert res.match_matrix["U_SRC"][10]["matched_keys"] == 1
    assert res.match_matrix["U_SRC"][9]["matched_keys"] == 0
