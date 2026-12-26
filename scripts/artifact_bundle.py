#!/usr/bin/env python3
"""Offline portable artifact bundle tool for GraphSentinel (pack, verify, extract).

Bundles and restores the seven non-dataset trained artifacts required to run
inference, checkpoint validation, baseline comparison, and synthetic dashboard
demos on a clean Git clone without bundling raw LANL data or Test results:

1. models/edge_standardizer.pt
2. local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/checkpoints/checkpoint_best.pt
3. local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/checkpoints/checkpoint_best.pt
4. local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt
5. artifacts/phase5_3/models/first_seen_edge.pkl
6. artifacts/phase5_3/models/isolation_forest.pkl
7. artifacts/phase5_3/models/one_class_svm.pkl

Note: Checksum verification establishes archive integrity against recorded
sizes and SHA-256 digests; it does not independently prove training provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Final

PRODUCTION_ARTIFACT_SPECS: Final[tuple[dict[str, Any], ...]] = (
    {
        "path": "models/edge_standardizer.pt",
        "size_bytes": 6259,
        "sha256": "ff98018b5c86a60c4251f6894d8b71e3855071305b780282aa933c68897d5138",
        "artifact_type": "edge_standardizer",
        "schema_version": "1.0",
        "metadata": {"train_end_time": 691200.0, "seed": 42, "is_fitted": True},
    },
    {
        "path": "local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/checkpoints/checkpoint_best.pt",
        "size_bytes": 1197875,
        "sha256": "ddc07bfb87b09ef15a41c93524d9d59925d8d7c8fdd17f366e53965dcf905930",
        "artifact_type": "gnn_checkpoint",
        "schema_version": "1.4",
        "metadata": {
            "model_architecture": "graphsage",
            "epoch": 1,
            "global_step": 986693,
            "compatible_config": "configs/graphsage_train.yaml",
            "selection_metric_name": "recall_at_100",
            "selection_metric_value": 0.011278195488721804,
            "selection_partition": "val",
        },
    },
    {
        "path": "local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/checkpoints/checkpoint_best.pt",
        "size_bytes": 1852451,
        "sha256": "335384087a14f8e8676220caac4b9503703a80cc9a1c443f8019cfd471a486f3",
        "artifact_type": "gnn_checkpoint",
        "schema_version": "1.4",
        "metadata": {
            "model_architecture": "gat",
            "epoch": 1,
            "global_step": 986693,
            "compatible_config": "configs/gat_train.yaml",
            "selection_metric_name": "recall_at_100",
            "selection_metric_value": 0.011278195488721804,
            "selection_partition": "val",
        },
    },
    {
        "path": "local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt",
        "size_bytes": 1853539,
        "sha256": "db0a9cca6507c884398aebaff079ca3d42b3de8c2f5a1f2f93f99f724dbfa310",
        "artifact_type": "gnn_checkpoint",
        "schema_version": "1.4",
        "metadata": {
            "model_architecture": "gat",
            "epoch": 2,
            "global_step": 1973260,
            "compatible_config": "configs/gat_train.yaml",
            "selection_metric_name": "recall_at_100",
            "selection_metric_value": 0.018796992481203006,
            "selection_partition": "val",
        },
    },
    {
        "path": "artifacts/phase5_3/models/first_seen_edge.pkl",
        "size_bytes": 3956111,
        "sha256": "66f7ae589a9c694f165ba2528972b4c8d87b6655a1e1f9989bb072fcc09292b3",
        "artifact_type": "baseline_model",
        "schema_version": "phase5.3",
        "metadata": {"model_key": "first_seen_edge", "logon_only": True, "seed": 42},
    },
    {
        "path": "artifacts/phase5_3/models/isolation_forest.pkl",
        "size_bytes": 832539,
        "sha256": "c884a4c581e2d48f35df8c66cc097abbe42fb66019a35bc3fc221b277d2e1003",
        "artifact_type": "baseline_model",
        "schema_version": "phase5.3",
        "metadata": {"model_key": "isolation_forest", "logon_only": True, "seed": 42},
    },
    {
        "path": "artifacts/phase5_3/models/one_class_svm.pkl",
        "size_bytes": 302938,
        "sha256": "50440a09819fbf32ad604d0946201b46b5864d8fbb88600ebf78a997de453089",
        "artifact_type": "baseline_model",
        "schema_version": "phase5.3",
        "metadata": {"model_key": "one_class_svm", "logon_only": True, "seed": 42},
    },
)

ALLOWLISTED_ARTIFACT_PATHS: Final[frozenset[str]] = frozenset(
    spec["path"] for spec in PRODUCTION_ARTIFACT_SPECS
)
ALLOWLISTED_META_FILES: Final[frozenset[str]] = frozenset(
    {"BUNDLE_MANIFEST.json", "SHA256SUMS.txt"}
)
ALLOWLISTED_ARCHIVE_FILES: Final[frozenset[str]] = (
    ALLOWLISTED_ARTIFACT_PATHS | ALLOWLISTED_META_FILES
)
_SPEC_BY_PATH: Final[dict[str, dict[str, Any]]] = {
    spec["path"]: spec for spec in PRODUCTION_ARTIFACT_SPECS
}


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _normalize_safe_relpath(raw_name: str) -> str:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe archive entry path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise ValueError(f"Absolute archive paths are prohibited: {raw_name!r}")
    pure = PurePosixPath(raw_name)
    if pure.is_absolute():
        raise ValueError(f"Absolute archive paths are prohibited: {raw_name!r}")
    for part in pure.parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Path traversal or non-canonical segment prohibited: {raw_name!r}")
    return pure.as_posix()


def _parse_sha256sums_text(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS.txt at line {line_no}: {raw_line!r}")
        digest = parts[0].lower()
        rel_path = _normalize_safe_relpath(parts[1].lstrip("*"))
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 hex digest at line {line_no}: {digest!r}")
        if rel_path in parsed:
            raise ValueError(f"Duplicate entry in SHA256SUMS.txt: {rel_path!r}")
        parsed[rel_path] = digest
    return parsed


def _build_bundle_manifest(
    root: Path,
    *,
    enforce_production_spec: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    records: list[dict[str, Any]] = []
    sum_lines: list[str] = []
    for spec in PRODUCTION_ARTIFACT_SPECS:
        rel_path = str(spec["path"])
        src = root / rel_path
        if not src.exists():
            raise FileNotFoundError(f"Missing required artifact '{rel_path}' under '{root}'.")
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"Artifact must be a regular non-symlink file: '{src}'.")
        size_bytes = int(src.stat().st_size)
        sha256 = _compute_sha256(src)
        if enforce_production_spec:
            if size_bytes != int(spec["size_bytes"]) or sha256 != str(spec["sha256"]):
                raise ValueError(
                    f"Artifact '{rel_path}' differs from authoritative production digest/size "
                    f"(got size={size_bytes}, sha256={sha256}; expected "
                    f"size={spec['size_bytes']}, sha256={spec['sha256']})."
                )
        records.append(
            {
                "path": rel_path,
                "size_bytes": size_bytes,
                "sha256": sha256,
                "artifact_type": spec["artifact_type"],
                "schema_version": spec["schema_version"],
                "metadata": spec["metadata"],
            }
        )
        sum_lines.append(f"{sha256}  {rel_path}")

    manifest: dict[str, Any] = {
        "bundle_version": "1.0",
        "manifest_mode": "production" if enforce_production_spec else "custom",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contains_lanl_data": False,
        "contains_test_evaluation": False,
        "integrity_scope_note": (
            "Checksums verify artifact integrity against recorded manifest values only; "
            "they do not independently verify training provenance."
        ),
        "d4_split_boundaries": {
            "train": [0, 691200],
            "val": [691200, 1036800],
            "test_isolated": [1036800, 1296000],
        },
        "artifacts": records,
    }
    return manifest, sum_lines


def pack_bundle(
    *,
    repo_root: Path,
    output_archive: Path,
    enforce_production_spec: bool = True,
    overwrite: bool = False,
    write_sidecar_sums: bool = False,
) -> dict[str, Any]:
    """Pack the 7 allowlisted non-dataset artifacts deterministically into a .tar.gz bundle."""
    root = repo_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root directory not found: '{root}'.")
    if output_archive.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing bundle '{output_archive}'; pass --overwrite."
        )

    manifest, sum_lines = _build_bundle_manifest(
        root, enforce_production_spec=enforce_production_spec
    )
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    sums_bytes = ("\n".join(sum_lines) + "\n").encode("utf-8")

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_archive.parent),
        prefix=f".{output_archive.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tf:
            for meta_name, data in (
                ("BUNDLE_MANIFEST.json", manifest_bytes),
                ("SHA256SUMS.txt", sums_bytes),
            ):
                info = tarfile.TarInfo(name=meta_name)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                tf.addfile(info, io.BytesIO(data))

            for spec in PRODUCTION_ARTIFACT_SPECS:
                rel_path = str(spec["path"])
                src = root / rel_path
                info = tarfile.TarInfo(name=rel_path)
                info.size = int(src.stat().st_size)
                info.mode = 0o644
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                with open(src, "rb") as f:
                    tf.addfile(info, f)
        os.replace(tmp_path, output_archive)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    archive_sha = _compute_sha256(output_archive)
    if write_sidecar_sums:
        sidecar = output_archive.parent / f"{output_archive.name}.sha256"
        sidecar.write_text(f"{archive_sha}  {output_archive.name}\n", encoding="utf-8")

    return {
        "command": "pack",
        "archive_path": str(output_archive),
        "archive_size_bytes": int(output_archive.stat().st_size),
        "archive_sha256": archive_sha,
        "artifact_count": len(PRODUCTION_ARTIFACT_SPECS),
        "manifest_mode": manifest["manifest_mode"],
        "contains_lanl_data": False,
        "contains_test_evaluation": False,
        "integrity_scope_note": manifest["integrity_scope_note"],
    }


def _stage_and_verify_archive(
    archive_path: Path,
    staging_dir: Path,
    *,
    enforce_production_spec: bool = True,
    expected_sha256sums_path: Path | None = None,
) -> dict[str, Any]:
    """Safely inspect, stage into temporary dir, and verify every archive entry."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Bundle archive not found: '{archive_path}'.")

    seen_files: set[str] = set()
    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(
                    f"Archive member '{member.name}' is a symbolic/hard link (prohibited)."
                )
            if not member.isreg():
                raise ValueError(
                    f"Non-regular archive member '{member.name}' (type={member.type!r}) prohibited."
                )
            rel_path = _normalize_safe_relpath(member.name)
            if rel_path not in ALLOWLISTED_ARCHIVE_FILES:
                raise ValueError(
                    f"Unexpected archive entry '{rel_path}' outside strict allowlist."
                )
            if rel_path in seen_files:
                raise ValueError(f"Duplicate archive entry '{rel_path}' prohibited.")
            seen_files.add(rel_path)

        missing = sorted(ALLOWLISTED_ARCHIVE_FILES - seen_files)
        if missing:
            raise ValueError(f"Bundle archive missing required entries: {missing}.")

        for member in members:
            rel_path = _normalize_safe_relpath(member.name)
            staged_target = staging_dir / rel_path
            staged_target.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is None:
                raise ValueError(f"Unable to read archive payload for '{rel_path}'.")
            with src_f, open(staged_target, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
            actual_bytes = int(staged_target.stat().st_size)
            if actual_bytes != int(member.size):
                raise ValueError(
                    f"Extracted size mismatch for '{rel_path}': {actual_bytes} != {member.size}."
                )

    manifest_raw = json.loads((staging_dir / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    if not isinstance(manifest_raw, dict):
        raise ValueError("Malformed BUNDLE_MANIFEST.json: expected JSON object.")
    if manifest_raw.get("bundle_version") != "1.0":
        raise ValueError(
            f"Unsupported bundle_version={manifest_raw.get('bundle_version')!r}; expected '1.0'."
        )
    if manifest_raw.get("contains_lanl_data") is not False:
        raise ValueError("Invalid bundle manifest: contains_lanl_data must be false.")
    if manifest_raw.get("contains_test_evaluation") is not False:
        raise ValueError("Invalid bundle manifest: contains_test_evaluation must be false.")

    artifacts_raw = manifest_raw.get("artifacts")
    if not isinstance(artifacts_raw, list) or len(artifacts_raw) != len(PRODUCTION_ARTIFACT_SPECS):
        raise ValueError("Malformed BUNDLE_MANIFEST.json: invalid artifacts inventory length.")

    sums_parsed = _parse_sha256sums_text(
        (staging_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    )
    if set(sums_parsed.keys()) != ALLOWLISTED_ARTIFACT_PATHS:
        raise ValueError("SHA256SUMS.txt inventory does not match exact allowlisted artifacts.")

    external_sums: dict[str, str] | None = None
    if expected_sha256sums_path is not None:
        if not expected_sha256sums_path.is_file():
            raise FileNotFoundError(
                f"Expected checksum file not found: '{expected_sha256sums_path}'."
            )
        external_sums = _parse_sha256sums_text(
            expected_sha256sums_path.read_text(encoding="utf-8")
        )
        if set(external_sums.keys()) != ALLOWLISTED_ARTIFACT_PATHS:
            raise ValueError(
                "External SHA256SUMS file does not match exact allowlisted artifact paths."
            )

    manifest_seen: set[str] = set()
    verified_records: list[dict[str, Any]] = []
    for rec in artifacts_raw:
        if not isinstance(rec, dict):
            raise ValueError("Malformed artifact record in BUNDLE_MANIFEST.json.")
        rel_path = _normalize_safe_relpath(str(rec.get("path", "")))
        if rel_path not in ALLOWLISTED_ARTIFACT_PATHS:
            raise ValueError(f"Non-allowlisted artifact in manifest: {rel_path!r}.")
        if rel_path in manifest_seen:
            raise ValueError(f"Duplicate artifact record in manifest: {rel_path!r}.")
        manifest_seen.add(rel_path)

        exp_size = rec.get("size_bytes")
        exp_sha = str(rec.get("sha256", "")).lower()
        if isinstance(exp_size, bool) or not isinstance(exp_size, int) or exp_size < 0:
            raise ValueError(f"Invalid size_bytes in manifest for '{rel_path}'.")
        if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
            raise ValueError(f"Invalid sha256 in manifest for '{rel_path}'.")

        staged_file = staging_dir / rel_path
        actual_size = int(staged_file.stat().st_size)
        actual_sha = _compute_sha256(staged_file)

        if actual_size != exp_size:
            raise ValueError(
                f"Size mismatch for '{rel_path}': actual={actual_size}, manifest={exp_size}."
            )
        if actual_sha != exp_sha:
            raise ValueError(
                f"SHA-256 mismatch for '{rel_path}': actual={actual_sha}, manifest={exp_sha}."
            )
        if sums_parsed[rel_path] != actual_sha:
            raise ValueError(
                f"SHA256SUMS.txt disagrees with '{rel_path}': "
                f"{sums_parsed[rel_path]} != {actual_sha}."
            )
        if external_sums is not None and external_sums[rel_path] != actual_sha:
            raise ValueError(
                f"External SHA-256 mismatch for '{rel_path}': "
                f"{external_sums[rel_path]} != {actual_sha}."
            )
        if enforce_production_spec:
            prod = _SPEC_BY_PATH[rel_path]
            if actual_size != int(prod["size_bytes"]) or actual_sha != str(prod["sha256"]):
                raise ValueError(
                    f"Production artifact specification mismatch for '{rel_path}': "
                    f"actual=(size={actual_size}, sha256={actual_sha}), "
                    f"expected=(size={prod['size_bytes']}, sha256={prod['sha256']})."
                )
        verified_records.append(
            {
                "path": rel_path,
                "size_bytes": actual_size,
                "sha256": actual_sha,
                "artifact_type": rec.get("artifact_type"),
                "schema_version": rec.get("schema_version"),
            }
        )

    if manifest_seen != ALLOWLISTED_ARTIFACT_PATHS:
        raise ValueError("Manifest missing one or more allowlisted artifacts.")

    return {
        "bundle_version": "1.0",
        "manifest_mode": manifest_raw.get("manifest_mode", "unknown"),
        "production_spec_enforced": enforce_production_spec,
        "verified_artifact_count": len(verified_records),
        "artifacts": verified_records,
        "integrity_scope_note": (
            "Integrity verified (allowlist, sizes, SHA-256) in isolated staging; "
            "this does not independently verify training provenance."
        ),
    }


def verify_bundle(
    *,
    archive_path: Path,
    enforce_production_spec: bool = True,
    expected_sha256sums_path: Path | None = None,
) -> dict[str, Any]:
    """Verify bundle structure, sizes, and SHA-256 digests in temporary staging."""
    with tempfile.TemporaryDirectory(prefix="gs_bundle_verify_") as tmp_dir:
        report = _stage_and_verify_archive(
            archive_path,
            Path(tmp_dir),
            enforce_production_spec=enforce_production_spec,
            expected_sha256sums_path=expected_sha256sums_path,
        )
    return {"command": "verify", "archive_path": str(archive_path), "valid": True, **report}


def extract_bundle(
    *,
    archive_path: Path,
    dest_dir: Path,
    overwrite: bool = False,
    enforce_production_spec: bool = True,
    expected_sha256sums_path: Path | None = None,
) -> dict[str, Any]:
    """Stage, verify, and atomically restore the 7 bundle artifacts under dest_dir."""
    dest = dest_dir.resolve()
    if dest.exists() and not dest.is_dir():
        raise NotADirectoryError(f"Destination exists and is not a directory: '{dest}'.")
    dest.mkdir(parents=True, exist_ok=True)

    # Reject pre-existing destination files before extracting unless --overwrite is passed.
    if not overwrite:
        existing = [
            rel_path
            for rel_path in sorted(ALLOWLISTED_ARTIFACT_PATHS)
            if (dest / rel_path).exists()
        ]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing destination artifact(s): {existing}. "
                "Pass --overwrite to replace atomically."
            )

    # Stage inside dest so os.replace() is same-filesystem atomic and zero partial files remain.
    staging_root = Path(tempfile.mkdtemp(dir=str(dest), prefix=".gs_bundle_stage_"))
    backup_root = Path(tempfile.mkdtemp(dir=str(dest), prefix=".gs_bundle_bak_"))
    placed_paths: list[Path] = []
    backed_up_pairs: list[tuple[Path, Path]] = []
    try:
        report = _stage_and_verify_archive(
            archive_path,
            staging_root,
            enforce_production_spec=enforce_production_spec,
            expected_sha256sums_path=expected_sha256sums_path,
        )

        # Double-check target safety and save backups if overwriting.
        for rel_path in sorted(ALLOWLISTED_ARTIFACT_PATHS):
            target = dest / rel_path
            if target.is_symlink():
                raise ValueError(f"Destination path is an unsafe symlink: '{target}'.")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Destination artifact appeared concurrently: '{target}'."
                    )
                bak = backup_root / rel_path
                bak.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, bak)
                backed_up_pairs.append((bak, target))

            staged = staging_root / rel_path
            os.replace(staged, target)
            placed_paths.append(target)

        return {
            "command": "extract",
            "archive_path": str(archive_path),
            "dest_dir": str(dest),
            "restored_files": [str(dest / p) for p in sorted(ALLOWLISTED_ARTIFACT_PATHS)],
            **report,
        }
    except BaseException:
        for placed in reversed(placed_paths):
            placed.unlink(missing_ok=True)
        for bak, orig in reversed(backed_up_pairs):
            if bak.exists():
                os.replace(bak, orig)
        raise
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
        shutil.rmtree(backup_root, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build parser for portable artifact bundle CLI."""
    parser = argparse.ArgumentParser(
        description="Pack, verify, and safely extract GraphSentinel portable artifact bundles.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Console output format ('text' or 'json'; default: text).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_pack = sub.add_parser("pack", help="Create a verified portable artifact .tar.gz bundle.")
    p_pack.add_argument("--repo-root", type=Path, default=Path("."), help="Source root dir.")
    p_pack.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .tar.gz bundle path.",
    )
    p_pack.add_argument("--overwrite", action="store_true", help="Overwrite existing output file.")
    p_pack.add_argument(
        "--write-sidecar-sums",
        action="store_true",
        help="Also write <archive>.sha256 sidecar checksum file.",
    )
    p_pack.add_argument(
        "--allow-custom-manifest",
        action="store_true",
        help="Record observed hashes/sizes instead of enforcing production digests (tests only).",
    )

    p_ver = sub.add_parser("verify", help="Verify archive safety, sizes, and SHA-256 digests.")
    p_ver.add_argument("--archive", type=Path, required=True, help="Bundle .tar.gz to verify.")
    p_ver.add_argument(
        "--expected-sha256sums",
        type=Path,
        default=None,
        help="Optional external SHA256SUMS.txt to cross-check against archive.",
    )
    p_ver.add_argument(
        "--allow-custom-manifest",
        action="store_true",
        help="Verify internal manifest consistency without requiring production digests (tests).",
    )

    p_ext = sub.add_parser(
        "extract",
        help="Stage, verify, and atomically restore artifacts under --dest.",
    )
    p_ext.add_argument("--archive", type=Path, required=True, help="Bundle .tar.gz to extract.")
    p_ext.add_argument("--dest", type=Path, default=Path("."), help="Target repository root dir.")
    p_ext.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing target artifacts atomically.",
    )
    p_ext.add_argument(
        "--expected-sha256sums",
        type=Path,
        default=None,
        help="Optional external SHA256SUMS.txt to enforce before placement.",
    )
    p_ext.add_argument(
        "--allow-custom-manifest",
        action="store_true",
        help="Allow synthetic/custom artifact digests matching internal manifest (tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for portable artifact bundle operations."""
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    try:
        if args.subcommand == "pack":
            payload = pack_bundle(
                repo_root=args.repo_root,
                output_archive=args.output,
                enforce_production_spec=not bool(args.allow_custom_manifest),
                overwrite=bool(args.overwrite),
                write_sidecar_sums=bool(args.write_sidecar_sums),
            )
        elif args.subcommand == "verify":
            payload = verify_bundle(
                archive_path=args.archive,
                enforce_production_spec=not bool(args.allow_custom_manifest),
                expected_sha256sums_path=args.expected_sha256sums,
            )
        elif args.subcommand == "extract":
            payload = extract_bundle(
                archive_path=args.archive,
                dest_dir=args.dest,
                overwrite=bool(args.overwrite),
                enforce_production_spec=not bool(args.allow_custom_manifest),
                expected_sha256sums_path=args.expected_sha256sums,
            )
        else:
            raise ValueError(f"Unsupported subcommand: {args.subcommand}")
    except (FileNotFoundError, FileExistsError, NotADirectoryError, ValueError) as exc:
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    except tarfile.TarError as exc:
        print(f"Error (TarError): {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(f"GraphSentinel Artifact Bundle ({payload['command']}): OK")
        for k in ("archive_path", "dest_dir", "archive_sha256", "manifest_mode"):
            if k in payload:
                print(f"  {k:22s}: {payload[k]}")
        if "integrity_scope_note" in payload:
            print(f"  Note                  : {payload['integrity_scope_note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
