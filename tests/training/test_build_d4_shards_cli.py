"""Synthetic tests for the D4 binary LogOn shard CLI wrapper."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from graphsentinel.training.stream_cache import BinaryEventBatchIterator
from graphsentinel.utils.chronological import TEST_END_TIME, TRAIN_END_TIME

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "build_d4_shards.py"
_SPEC = importlib.util.spec_from_file_location("build_d4_shards", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
build_d4_shards = importlib.util.module_from_spec(_SPEC)
sys.modules["build_d4_shards"] = build_d4_shards
_SPEC.loader.exec_module(build_d4_shards)


def _write_synthetic_auth(path: Path) -> Path:
    lines = [
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Interactive,LogOn,Success",
        "20,U2@DOM1,U2@DOM1,C2,C3,Kerberos,Network,LogOn,Success",
        "50,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Interactive,LogOff,Success",
        f"{TRAIN_END_TIME + 10},U3@DOM1,U3@DOM1,C3,C4,Kerberos,Network,LogOn,Success",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_build_d4_shards_cli_help_and_no_json_alias() -> None:
    parser = build_d4_shards.build_arg_parser()
    assert build_d4_shards.main(["--help"]) == 0
    with pytest.raises(SystemExit):
        parser.parse_args(["--json"])


def test_build_d4_shards_cli_creates_verified_shards_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auth_file = _write_synthetic_auth(tmp_path / "auth.txt")
    cache_dir = tmp_path / "d4_cache"

    rc = build_d4_shards.main(
        [
            "--auth-path",
            str(auth_file),
            "--cache-dir",
            str(cache_dir),
            "--chunk-rows",
            "2",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["split_counts"]["train"] == 2
    assert payload["split_counts"]["validation"] == 1
    assert payload["split_counts"]["test"] == 0
    assert payload["labels_used"] is False
    assert payload["max_time_capped_to_d4_window"] is True
    assert (cache_dir / "vocab_manifest.json").is_file()

    it = BinaryEventBatchIterator(cache_dir, split="train", verify_checksum=True)
    assert it.count_eligible_events() == 2

    # Refuses overwrite by default
    rc_dup = build_d4_shards.main(
        [
            "--auth-path",
            str(auth_file),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert rc_dup == 1
    assert "--overwrite" in capsys.readouterr().err

    # Allows rebuild with --overwrite and --format text
    rc_overwrite = build_d4_shards.main(
        [
            "--auth-path",
            str(auth_file),
            "--cache-dir",
            str(cache_dir),
            "--overwrite",
            "--format",
            "text",
        ]
    )
    assert rc_overwrite == 0
    assert "D4 Binary LogOn Shard Build Complete" in capsys.readouterr().out


def test_build_d4_shards_cli_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auth_file = _write_synthetic_auth(tmp_path / "auth.txt")
    cache_dir = tmp_path / "cache"

    assert (
        build_d4_shards.main(
            [
                "--auth-path",
                str(auth_file),
                "--cache-dir",
                str(cache_dir),
                "--max-time",
                str(TEST_END_TIME + 1),
            ]
        )
        == 2
    )
    assert "D4 window" in capsys.readouterr().err

    assert (
        build_d4_shards.main(
            [
                "--auth-path",
                str(auth_file),
                "--cache-dir",
                str(cache_dir),
                "--chunk-rows",
                "0",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()

    assert (
        build_d4_shards.main(
            [
                "--auth-path",
                str(tmp_path / "missing.txt"),
                "--cache-dir",
                str(cache_dir),
            ]
        )
        == 1
    )
    assert "not found" in capsys.readouterr().err


def test_build_d4_shards_cli_subprocess_invocation() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/build_d4_shards.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--format {text,json}" in proc.stdout
    assert "--json" not in proc.stdout
