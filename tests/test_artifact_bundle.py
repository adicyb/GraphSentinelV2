"""Synthetic security and functional tests for scripts/artifact_bundle.py."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "artifact_bundle.py"
_SPEC = importlib.util.spec_from_file_location("artifact_bundle", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
artifact_bundle = importlib.util.module_from_spec(_SPEC)
sys.modules["artifact_bundle"] = artifact_bundle
_SPEC.loader.exec_module(artifact_bundle)


def _populate_synthetic_repo(root: Path, *, seed_tag: bytes = b"v1") -> Path:
    for idx, spec in enumerate(artifact_bundle.PRODUCTION_ARTIFACT_SPECS):
        p = root / str(spec["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"SYNTH_ARTIFACT_" + seed_tag + f"_{idx}\n".encode("ascii"))
    return root


def _make_raw_tar(path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for info, payload in entries:
            if payload is None:
                tf.addfile(info)
            else:
                tf.addfile(info, io.BytesIO(payload))
    return path


def test_pack_verify_and_extract_synthetic_bundle_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_root = _populate_synthetic_repo(tmp_path / "src_repo", seed_tag=b"A")
    archive = tmp_path / "bundle.tar.gz"
    dest_root = tmp_path / "clean_clone"

    # Without --allow-custom-manifest, synthetic blobs must fail production digest check.
    with pytest.raises(ValueError, match="authoritative production digest"):
        artifact_bundle.pack_bundle(
            repo_root=src_root,
            output_archive=archive,
            enforce_production_spec=True,
        )

    assert (
        artifact_bundle.main(
            [
                "--format",
                "json",
                "pack",
                "--repo-root",
                str(src_root),
                "--output",
                str(archive),
                "--allow-custom-manifest",
                "--write-sidecar-sums",
            ]
        )
        == 0
    )
    pack_out = json.loads(capsys.readouterr().out)
    assert pack_out["artifact_count"] == 7
    assert pack_out["contains_lanl_data"] is False
    assert pack_out["contains_test_evaluation"] is False
    assert "do not independently verify training provenance" in pack_out["integrity_scope_note"]
    assert (tmp_path / "bundle.tar.gz.sha256").is_file()

    # Verify in default production mode MUST reject synthetic bundle.
    assert artifact_bundle.main(["verify", "--archive", str(archive)]) == 1
    _ = capsys.readouterr()

    # Verify in custom-manifest mode succeeds and distinguishes integrity vs provenance.
    assert (
        artifact_bundle.main(
            [
                "--format",
                "json",
                "verify",
                "--archive",
                str(archive),
                "--allow-custom-manifest",
            ]
        )
        == 0
    )
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["valid"] is True
    assert "does not independently verify training provenance" in ver_out["integrity_scope_note"]

    # Extract cleanly into empty destination.
    assert (
        artifact_bundle.main(
            [
                "--format",
                "json",
                "extract",
                "--archive",
                str(archive),
                "--dest",
                str(dest_root),
                "--allow-custom-manifest",
            ]
        )
        == 0
    )
    ext_out = json.loads(capsys.readouterr().out)
    assert len(ext_out["restored_files"]) == 7
    for spec in artifact_bundle.PRODUCTION_ARTIFACT_SPECS:
        rel = str(spec["path"])
        assert (dest_root / rel).read_bytes() == (src_root / rel).read_bytes()
    assert not (dest_root / "BUNDLE_MANIFEST.json").exists()
    assert not (dest_root / "SHA256SUMS.txt").exists()

    # Overwrite refused by default and leaves existing files intact.
    sentinel = dest_root / "models/edge_standardizer.pt"
    sentinel.write_bytes(b"KEEP_ME_UNTOUCHED")
    assert (
        artifact_bundle.main(
            [
                "extract",
                "--archive",
                str(archive),
                "--dest",
                str(dest_root),
                "--allow-custom-manifest",
            ]
        )
        == 1
    )
    assert "Pass --overwrite" in capsys.readouterr().err
    assert sentinel.read_bytes() == b"KEEP_ME_UNTOUCHED"

    # Explicit --overwrite succeeds atomically.
    assert (
        artifact_bundle.main(
            [
                "extract",
                "--archive",
                str(archive),
                "--dest",
                str(dest_root),
                "--overwrite",
                "--allow-custom-manifest",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert sentinel.read_bytes() == (src_root / "models/edge_standardizer.pt").read_bytes()


def test_extract_refuses_unsafe_tar_entries_and_prevents_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_root = _populate_synthetic_repo(tmp_path / "src_repo", seed_tag=b"SAFE")
    valid_archive = tmp_path / "valid.tar.gz"
    artifact_bundle.pack_bundle(
        repo_root=src_root,
        output_archive=valid_archive,
        enforce_production_spec=False,
    )

    with tarfile.open(valid_archive, "r:gz") as tf:
        base_entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
        for m in tf.getmembers():
            f = tf.extractfile(m)
            assert f is not None
            base_entries.append((m, f.read()))

    malicious_specs: list[tuple[str, tarfile.TarInfo, bytes | None, str]] = []
    # 1. Path traversal
    m_trav = tarfile.TarInfo(name="../escape.txt")
    m_trav.size = 4
    malicious_specs.append(("trav", m_trav, b"evil", "Path traversal"))
    # 2. Absolute path
    m_abs = tarfile.TarInfo(name="/tmp/abs_evil.txt")
    m_abs.size = 4
    malicious_specs.append(("abs", m_abs, b"evil", "Absolute archive paths"))
    # 3. Symlink
    m_sym = tarfile.TarInfo(name="models/edge_standardizer.pt")
    m_sym.type = tarfile.SYMTYPE
    m_sym.linkname = "/etc/passwd"
    malicious_specs.append(("sym", m_sym, None, "symbolic/hard link"))
    # 4. Hardlink
    m_lnk = tarfile.TarInfo(name="models/edge_standardizer.pt")
    m_lnk.type = tarfile.LNKTYPE
    m_lnk.linkname = "BUNDLE_MANIFEST.json"
    malicious_specs.append(("lnk", m_lnk, None, "symbolic/hard link"))
    # 5. Non-allowlisted regular file
    m_extra = tarfile.TarInfo(name="models/unexpected.pt")
    m_extra.size = 4
    malicious_specs.append(("extra", m_extra, b"evil", "outside strict allowlist"))

    dest_clean = tmp_path / "dest_clean"
    for label, bad_info, bad_bytes, err_pat in malicious_specs:
        entries = list(base_entries)
        if label in ("sym", "lnk"):
            entries = [e for e in entries if e[0].name != bad_info.name]
        entries.append((bad_info, bad_bytes))
        bad_tar = _make_raw_tar(tmp_path / f"bad_{label}.tar.gz", entries)
        with pytest.raises(ValueError, match=err_pat):
            artifact_bundle.extract_bundle(
                archive_path=bad_tar,
                dest_dir=dest_clean,
                enforce_production_spec=False,
            )
        assert not (dest_clean / "models/edge_standardizer.pt").exists()
        assert not any(p.name.startswith(".gs_bundle_") for p in tmp_path.iterdir())

    # Tampered SHA-256 must fail before any target file is written.
    tampered_entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    for info, payload in base_entries:
        if info.name == "models/edge_standardizer.pt":
            assert payload is not None
            payload = b"X" * len(payload)
        tampered_entries.append((info, payload))
    tampered_tar = _make_raw_tar(tmp_path / "tampered.tar.gz", tampered_entries)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifact_bundle.extract_bundle(
            archive_path=tampered_tar,
            dest_dir=dest_clean,
            enforce_production_spec=False,
        )
    assert not (dest_clean / "models/edge_standardizer.pt").exists()

    # Simulate mid-placement atomic rollback when --overwrite replaces pre-existing files.
    dest_existing = tmp_path / "dest_existing"
    _populate_synthetic_repo(dest_existing, seed_tag=b"ORIGINAL")
    orig_replace = artifact_bundle.os.replace
    calls = 0

    def _fail_on_third_replace(src: str | Path, dst: str | Path) -> None:
        nonlocal calls
        if ".gs_bundle_stage_" in str(src):
            calls += 1
            if calls == 3:
                raise OSError("Simulated mid-placement I/O error")
        orig_replace(src, dst)

    monkeypatch.setattr(artifact_bundle.os, "replace", _fail_on_third_replace)
    with pytest.raises(OSError, match="Simulated mid-placement"):
        artifact_bundle.extract_bundle(
            archive_path=valid_archive,
            dest_dir=dest_existing,
            overwrite=True,
            enforce_production_spec=False,
        )
    # All originals must remain intact after rollback (zero partial restoration).
    orig_ref = _populate_synthetic_repo(tmp_path / "orig_ref", seed_tag=b"ORIGINAL")
    for spec in artifact_bundle.PRODUCTION_ARTIFACT_SPECS:
        rel = str(spec["path"])
        assert (dest_existing / rel).read_bytes() == (orig_ref / rel).read_bytes()
