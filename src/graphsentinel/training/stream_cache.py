"""Lossless binary LogOn event shard cache for bounded-memory D4 GNN streaming.

Implements Phase 6.2.13 (Phase 6.2.10 Rank 3) under Architectural Decision A10 and D4:
- Encodes eligible chronological LogOn events into fixed-width little-endian 24-byte
  structured records:
    (time: <u4, line_no: <u8, u_id: <u4, s_id: <u4, d_id: <u4)
- Performs strict integer-width validation (no silent wraparound/truncation), D4 partition
  bounds checks, and chronological monotonicity checks.
- Stages shards + manifest in an isolated same-filesystem temporary directory, validates
  counts/sizes/monotonicity/vocab watermarks/checksums before atomic publication, and
  protects any existing valid cache if a rebuild fails.
- Enforces partition vocabulary isolation (`train` sees only train entities; `validation`
  sees only train+val entities) with zero Red Team imports or label access.
- Provides O(log N) binary search slice seeking and zero-dataclass
  ``iter_vectorized_timestamp_slices()`` over NumPy memmap chunks.
"""

from __future__ import annotations

import gzip
import json
import os
import resource
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from graphsentinel.graph.entity_index import EntityIndexer
from graphsentinel.ingestion.lanl.auth import parse_line
from graphsentinel.ingestion.lanl.records import AuthRecord
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.stream import StreamMetrics
from graphsentinel.utils.chronological import (
    TEST_END_TIME,
    TEST_START_TIME,
    TRAIN_END_TIME,
    TRAIN_START_TIME,
    VAL_END_TIME,
    VAL_START_TIME,
)
from graphsentinel.utils.provenance import compute_file_sha256, write_json_atomic

CACHE_SCHEMA_VERSION: Final[str] = "1.1"
SUPPORTED_CACHE_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"1.0", "1.1"})

UINT32_MAX: Final[int] = 0xFFFF_FFFF
UINT64_MAX: Final[int] = 0xFFFF_FFFF_FFFF_FFFF

LOGON_SHARD_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("time", "<u4"),
        ("line_no", "<u8"),
        ("u_id", "<u4"),
        ("s_id", "<u4"),
        ("d_id", "<u4"),
    ]
)

PARTITION_WINDOWS: Final[dict[str, tuple[int, int]]] = {
    "train": (TRAIN_START_TIME, TRAIN_END_TIME),
    "validation": (VAL_START_TIME, VAL_END_TIME),
    "test": (TEST_START_TIME, TEST_END_TIME),
}

_SPLIT_FILENAMES: Final[dict[str, str]] = {
    "train": "train_logon_d4.bin",
    "validation": "val_logon_d4.bin",
    "test": "test_logon_d4.bin",
}


@dataclass(frozen=True, slots=True)
class VectorizedTimestampSlice:
    """Zero-copy memmap chunk slice of same-timestamp LogOn events."""

    timestamp: float
    times: np.ndarray
    line_nos: np.ndarray
    u_ids: np.ndarray
    s_ids: np.ndarray
    d_ids: np.ndarray
    is_last_for_timestamp: bool

    def __len__(self) -> int:
        """Return number of events in this slice."""
        return int(self.u_ids.size)


@dataclass(frozen=True)
class ShardBuildSummary:
    """Metadata summary returned after building and verifying D4 binary LogOn shards."""

    cache_dir: Path
    manifest_path: Path
    split_counts: dict[str, int]
    total_users: int
    total_hosts: int
    train_vocab_users: int
    train_vocab_hosts: int
    val_vocab_users: int = 0
    val_vocab_hosts: int = 0
    build_elapsed_sec: float = 0.0
    peak_rss_mb: float = 0.0
    split_sha256: dict[str, str] | None = None


def _source_signature(auth_path: Path) -> dict[str, Any]:
    resolved = auth_path.resolve()
    stat = resolved.stat()
    return {
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _split_for_time(t: int) -> str | None:
    if TRAIN_START_TIME <= t < TRAIN_END_TIME:
        return "train"
    if VAL_START_TIME <= t < VAL_END_TIME:
        return "validation"
    if TEST_START_TIME <= t < TEST_END_TIME:
        return "test"
    return None


def _iter_raw_auth_bytes(path: Path) -> Iterator[bytes]:
    """Stream raw lines as bytes with buffered gzip decompression when available."""
    if path.suffix == ".gz":
        gzip_bin = shutil.which("gzip")
        if gzip_bin is not None:
            proc = subprocess.Popen(
                [gzip_bin, "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=4 * 1024 * 1024,
            )
            assert proc.stdout is not None
            try:
                yield from proc.stdout
            finally:
                proc.stdout.close()
                rc = proc.wait()
                stderr_out = (
                    proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                )
                if proc.stderr is not None:
                    proc.stderr.close()
                if rc not in (0, -13):  # -13 = SIGPIPE on early D4 bound break
                    raise RuntimeError(f"gzip decompression failed (rc={rc}): {stderr_out}")
            return
        with gzip.open(path, "rb") as f:
            yield from f
        return

    with open(path, "rb") as f:
        yield from f


def _flush_chunk_to_file(
    handle: Any,
    t_buf: list[int],
    ln_buf: list[int],
    u_buf: list[int],
    s_buf: list[int],
    d_buf: list[int],
) -> None:
    """Validate integer widths and write a contiguous structured chunk to binary file."""
    n = len(t_buf)
    if n == 0:
        return

    t_arr = np.asarray(t_buf, dtype=np.int64)
    if int(t_arr.min()) < 0 or int(t_arr.max()) > UINT32_MAX:
        raise ValueError("Timestamp overflow for uint32 binary shard field.")
    u_arr = np.asarray(u_buf, dtype=np.int64)
    if int(u_arr.min()) < 0 or int(u_arr.max()) > UINT32_MAX:
        raise ValueError("User ID overflow for uint32 binary shard field.")
    s_arr = np.asarray(s_buf, dtype=np.int64)
    if int(s_arr.min()) < 0 or int(s_arr.max()) > UINT32_MAX:
        raise ValueError("Source host ID overflow for uint32 binary shard field.")
    d_arr = np.asarray(d_buf, dtype=np.int64)
    if int(d_arr.min()) < 0 or int(d_arr.max()) > UINT32_MAX:
        raise ValueError("Destination host ID overflow for uint32 binary shard field.")
    if min(ln_buf) < 0 or max(ln_buf) > UINT64_MAX:
        raise ValueError("Line number overflow for uint64 binary shard field.")

    chunk = np.empty(n, dtype=LOGON_SHARD_DTYPE)
    chunk["time"] = t_arr.astype("<u4", copy=False)
    chunk["line_no"] = np.asarray(ln_buf, dtype="<u8")
    chunk["u_id"] = u_arr.astype("<u4", copy=False)
    chunk["s_id"] = s_arr.astype("<u4", copy=False)
    chunk["d_id"] = d_arr.astype("<u4", copy=False)
    handle.write(chunk.tobytes())

    t_buf.clear()
    ln_buf.clear()
    u_buf.clear()
    s_buf.clear()
    d_buf.clear()


def _validate_staged_shard(
    path: Path,
    split_name: str,
    expected_count: int,
    max_user_id: int,
    max_host_id: int,
    chunk_rows: int = 500_000,
) -> tuple[int, int | None, int | None]:
    """Validate staged shard size, monotonicity, bounds, IDs, and distinct timestamps."""
    expected_bytes = expected_count * int(LOGON_SHARD_DTYPE.itemsize)
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Staged shard size mismatch for {path}: expected {expected_bytes} bytes "
            f"({expected_count} * 24), got {actual_bytes}"
        )
    if expected_count == 0:
        return 0, None, None

    min_t, max_t = PARTITION_WINDOWS[split_name]
    mmap = np.memmap(path, dtype=LOGON_SHARD_DTYPE, mode="r", shape=(expected_count,))
    distinct_ts = 0
    prev_last_t: int | None = None
    first_t: int | None = None
    last_t: int | None = None

    for start in range(0, expected_count, chunk_rows):
        end = min(start + chunk_rows, expected_count)
        chunk = mmap[start:end]
        ts = chunk["time"]
        chunk_min_t = int(ts.min())
        chunk_max_t = int(ts.max())
        if chunk_min_t < min_t or chunk_max_t >= max_t:
            raise ValueError(
                f"Staged shard {split_name} timestamp range [{chunk_min_t}, {chunk_max_t}] "
                f"violates partition bounds [{min_t}, {max_t})."
            )
        if prev_last_t is not None and int(ts[0]) < prev_last_t:
            raise ValueError(f"Non-monotonic timestamp across chunks in staged shard {split_name}.")
        if ts.size > 1 and not bool(np.all(ts[1:] >= ts[:-1])):
            raise ValueError(f"Non-monotonic timestamp inside staged shard {split_name}.")

        if int(chunk["u_id"].max()) >= max_user_id:
            raise ValueError(
                f"User ID leakage/out-of-bounds in staged {split_name}: max_allowed={max_user_id}"
            )
        if max(int(chunk["s_id"].max()), int(chunk["d_id"].max())) >= max_host_id:
            raise ValueError(
                f"Host ID leakage/out-of-bounds in staged {split_name}: max_allowed={max_host_id}"
            )

        changes = int(np.sum(ts[1:] != ts[:-1])) if ts.size > 1 else 0
        distinct_ts += changes + (1 if (prev_last_t is None or int(ts[0]) != prev_last_t) else 0)
        if first_t is None:
            first_t = int(ts[0])
        last_t = int(ts[-1])
        prev_last_t = last_t

    del mmap
    return distinct_ts, first_t, last_t


def _publish_staged_artifacts_atomically(
    staged_targets: list[tuple[Path, Path]],
) -> None:
    """Atomically promote staged shards and manifest, preserving/restoring live cache on fail."""
    backup_suffix = f".bak.{uuid.uuid4().hex}"
    backups: list[tuple[Path, Path]] = []

    try:
        # Back up any pre-existing live files before promoting replacements.
        for _, live_path in staged_targets:
            if live_path.exists():
                bak_path = live_path.with_name(live_path.name + backup_suffix)
                os.replace(live_path, bak_path)
                backups.append((bak_path, live_path))

        # Promote shards first and vocab_manifest.json last.
        for staged_path, live_path in staged_targets:
            os.replace(staged_path, live_path)
    except Exception:
        # Restore previous valid live files if any promotion step failed.
        for _, live_path in staged_targets:
            if live_path.exists():
                live_path.unlink(missing_ok=True)
        for bak_path, live_path in backups:
            if bak_path.exists():
                os.replace(bak_path, live_path)
        raise
    else:
        for bak_path, _ in backups:
            bak_path.unlink(missing_ok=True)


def build_d4_event_shards(
    auth_path: str | Path,
    cache_dir: str | Path,
    chunk_rows: int = 250_000,
    max_time: int = TEST_END_TIME,
    verify_source: bool = True,
) -> ShardBuildSummary:
    """Convert raw LANL auth telemetry into verified lossless binary LogOn shards.

    Zero Red Team labels are imported or accessed. Entity vocabularies are interned
    strictly in chronological order, recording D4 vocabulary watermarks at
    TRAIN_END_TIME (691,200s) and VAL_END_TIME (1,036,800s).

    All shards and metadata are built and verified in an isolated staging directory
    before atomically replacing any live cache files.
    """
    t0 = time.perf_counter()
    src = Path(auth_path)
    if not src.exists():
        raise FileNotFoundError(f"Raw authentication source not found: {src}")
    eff_max_time = int(max_time)
    if eff_max_time > TEST_END_TIME:
        raise ValueError(f"max_time={eff_max_time} exceeds D4 TEST_END_TIME ({TEST_END_TIME})")

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir / f".staging_{uuid.uuid4().hex}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    indexer = EntityIndexer()
    counts: dict[str, int] = {k: 0 for k in _SPLIT_FILENAMES}
    t_bufs: dict[str, list[int]] = {k: [] for k in _SPLIT_FILENAMES}
    ln_bufs: dict[str, list[int]] = {k: [] for k in _SPLIT_FILENAMES}
    u_bufs: dict[str, list[int]] = {k: [] for k in _SPLIT_FILENAMES}
    s_bufs: dict[str, list[int]] = {k: [] for k in _SPLIT_FILENAMES}
    d_bufs: dict[str, list[int]] = {k: [] for k in _SPLIT_FILENAMES}

    staged_files = {k: staging_dir / fname for k, fname in _SPLIT_FILENAMES.items()}
    frozen_train = False
    frozen_val = False
    train_vocab_users = 0
    train_vocab_hosts = 0
    val_vocab_users = 0
    val_vocab_hosts = 0

    try:
        handles = {k: open(p, "wb") for k, p in staged_files.items()}
        try:
            prev_time = -1
            for line_no, raw_bytes in enumerate(_iter_raw_auth_bytes(src), start=1):
                try:
                    raw_str = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    continue

                clean = raw_str.rstrip("\r\n")
                if not clean:
                    continue

                parts = clean.split(",")
                if len(parts) != 9:
                    continue
                if "" in parts:
                    continue

                t_str = parts[0]
                if t_str.isascii() and t_str.isdigit():
                    t = int(t_str)
                else:
                    parsed = parse_line(clean)
                    if not isinstance(parsed, AuthRecord):
                        continue
                    t = int(parsed.time)

                if t < 0:
                    continue
                if prev_time >= 0 and t < prev_time:
                    raise ValueError(
                        f"Chronological regression detected at line {line_no}: "
                        f"current timestamp {t} < previous timestamp {prev_time}."
                    )
                if t >= eff_max_time:
                    break
                if t < TRAIN_START_TIME:
                    continue
                prev_time = t

                if parts[7] != "LogOn":
                    continue

                if not frozen_train and t >= TRAIN_END_TIME:
                    train_vocab_users, train_vocab_hosts = indexer.freeze_training_vocabulary()
                    frozen_train = True
                if not frozen_val and t >= VAL_END_TIME:
                    val_vocab_users = indexer.num_users
                    val_vocab_hosts = indexer.num_hosts
                    frozen_val = True

                u_id = indexer.intern_user(parts[1])
                s_id = indexer.intern_host(parts[3])
                d_id = indexer.intern_host(parts[4])

                split_name = _split_for_time(t)
                if split_name is None:
                    continue

                t_bufs[split_name].append(t)
                ln_bufs[split_name].append(line_no)
                u_bufs[split_name].append(u_id)
                s_bufs[split_name].append(s_id)
                d_bufs[split_name].append(d_id)
                counts[split_name] += 1

                if len(t_bufs[split_name]) >= chunk_rows:
                    _flush_chunk_to_file(
                        handles[split_name],
                        t_bufs[split_name],
                        ln_bufs[split_name],
                        u_bufs[split_name],
                        s_bufs[split_name],
                        d_bufs[split_name],
                    )

            for split_name in _SPLIT_FILENAMES:
                _flush_chunk_to_file(
                    handles[split_name],
                    t_bufs[split_name],
                    ln_bufs[split_name],
                    u_bufs[split_name],
                    s_bufs[split_name],
                    d_bufs[split_name],
                )
        finally:
            for h in handles.values():
                h.close()

        if not frozen_train:
            train_vocab_users, train_vocab_hosts = indexer.freeze_training_vocabulary()
        if not frozen_val:
            val_vocab_users = indexer.num_users
            val_vocab_hosts = indexer.num_hosts
        test_vocab_users = indexer.num_users
        test_vocab_hosts = indexer.num_hosts

        split_vocab_caps = {
            "train": (train_vocab_users, train_vocab_hosts),
            "validation": (val_vocab_users, val_vocab_hosts),
            "test": (test_vocab_users, test_vocab_hosts),
        }

        splits_meta: dict[str, dict[str, Any]] = {}
        split_hashes: dict[str, str] = {}
        for split_name, path in staged_files.items():
            max_u, max_h = split_vocab_caps[split_name]
            distinct_ts, first_t, last_t = _validate_staged_shard(
                path=path,
                split_name=split_name,
                expected_count=counts[split_name],
                max_user_id=max_u,
                max_host_id=max_h,
            )
            min_t, max_t = PARTITION_WINDOWS[split_name]
            sha = compute_file_sha256(path)
            split_hashes[split_name] = sha
            splits_meta[split_name] = {
                "file": path.name,
                "num_events": counts[split_name],
                "byte_size": counts[split_name] * int(LOGON_SHARD_DTYPE.itemsize),
                "distinct_timestamps": distinct_ts,
                "min_time": min_t,
                "max_time": max_t,
                "first_observed_time": first_t,
                "last_observed_time": last_t,
                "sha256": sha,
            }

        manifest: dict[str, Any] = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "endianness": "little",
            "dtype_bytes": int(LOGON_SHARD_DTYPE.itemsize),
            "fields": [[name, str(dt)] for name, dt in LOGON_SHARD_DTYPE.descr],
            "source_signature": _source_signature(src) if verify_source else None,
            "train_vocab_users": train_vocab_users,
            "train_vocab_hosts": train_vocab_hosts,
            "val_vocab_users": val_vocab_users,
            "val_vocab_hosts": val_vocab_hosts,
            "test_vocab_users": test_vocab_users,
            "test_vocab_hosts": test_vocab_hosts,
            "users": list(indexer.users._id_to_str),
            "hosts": list(indexer.hosts._id_to_str),
            "splits": splits_meta,
        }
        staged_manifest = staging_dir / "vocab_manifest.json"
        write_json_atomic(staged_manifest, manifest)

        # Verify staging cache cleanly opens with full checksum validation before publication.
        for split_name in _SPLIT_FILENAMES:
            _ = BinaryEventBatchIterator(staging_dir, split=split_name, verify_checksum=True)

        # Atomic publication: binary shards first, vocab_manifest.json last.
        promote_pairs = [
            (staged_files[s], out_dir / fname) for s, fname in _SPLIT_FILENAMES.items()
        ]
        live_manifest = out_dir / "vocab_manifest.json"
        promote_pairs.append((staged_manifest, live_manifest))
        _publish_staged_artifacts_atomically(promote_pairs)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return ShardBuildSummary(
        cache_dir=out_dir,
        manifest_path=out_dir / "vocab_manifest.json",
        split_counts=counts,
        total_users=indexer.num_users,
        total_hosts=indexer.num_hosts,
        train_vocab_users=train_vocab_users,
        train_vocab_hosts=train_vocab_hosts,
        val_vocab_users=val_vocab_users,
        val_vocab_hosts=val_vocab_hosts,
        build_elapsed_sec=round(elapsed, 4),
        peak_rss_mb=rss_mb,
        split_sha256=split_hashes,
    )


def _validate_manifest_and_split(
    manifest: Any,
    norm_split: str,
    shard_path: Path,
    verify_checksum: bool,
) -> tuple[dict[str, Any], int]:
    """Validate manifest schema, field width, file byte size, and SHA-256 digest."""
    if not isinstance(manifest, dict):
        raise ValueError("Invalid cache manifest: expected JSON object.")

    schema_ver = manifest.get("schema_version")
    if schema_ver not in SUPPORTED_CACHE_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported stream cache schema_version={schema_ver!r}; "
            f"expected one of {sorted(SUPPORTED_CACHE_SCHEMA_VERSIONS)}"
        )

    dtype_bytes = manifest.get("dtype_bytes")
    if dtype_bytes != int(LOGON_SHARD_DTYPE.itemsize):
        raise ValueError(
            f"Invalid stream cache dtype_bytes={dtype_bytes!r}; "
            f"expected {LOGON_SHARD_DTYPE.itemsize}"
        )

    endianness = manifest.get("endianness")
    if endianness is not None and endianness != "little":
        raise ValueError(f"Unsupported endianness={endianness!r}; expected 'little'.")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or norm_split not in splits:
        raise ValueError(f"Cache manifest missing split '{norm_split}'.")

    split_meta = splits[norm_split]
    if (
        not isinstance(split_meta, dict)
        or "file" not in split_meta
        or "num_events" not in split_meta
    ):
        raise ValueError(f"Malformed split metadata for '{norm_split}'.")

    default_min, default_max = PARTITION_WINDOWS[norm_split]
    if split_meta.get("min_time") != default_min or split_meta.get("max_time") != default_max:
        raise ValueError(
            f"Manifest bounds {split_meta.get('min_time')}..{split_meta.get('max_time')} do not "
            f"match D4 bounds [{default_min}, {default_max}) for '{norm_split}'."
        )

    num_events = int(split_meta["num_events"])
    if num_events < 0:
        raise ValueError(f"Negative num_events={num_events} for '{norm_split}'.")

    expected_bytes = num_events * int(LOGON_SHARD_DTYPE.itemsize)
    declared_bytes = split_meta.get("byte_size")
    if declared_bytes is not None and int(declared_bytes) != expected_bytes:
        raise ValueError(
            f"Declared byte_size={declared_bytes} != expected {expected_bytes} for '{norm_split}'."
        )

    if not shard_path.exists():
        raise FileNotFoundError(f"Missing shard binary file: {shard_path}")

    actual_bytes = shard_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Shard file size mismatch for {shard_path}: expected {expected_bytes} bytes, "
            f"got {actual_bytes}"
        )

    if verify_checksum:
        expected_sha = split_meta.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"Missing or malformed SHA-256 digest in manifest for '{norm_split}'.")
        actual_sha = compute_file_sha256(shard_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Shard SHA-256 mismatch for {shard_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

    return split_meta, num_events


class BinaryEventBatchIterator:
    """Memory-bounded binary shard reader yielding exact ChronologicalEventIterator parity."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        min_time: int | None = None,
        max_time: int | None = None,
        max_events: int | None = None,
        chunk_rows: int = 500_000,
        verify_checksum: bool = False,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        norm_split = "validation" if split.lower() in ("val", "validation") else split.lower()
        if norm_split not in PARTITION_WINDOWS:
            raise ValueError(f"Unsupported split '{split}'. Expected train, validation, or test.")
        self.split = norm_split

        manifest_path = self.cache_dir / "vocab_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing shard manifest: {manifest_path}")

        with open(manifest_path, encoding="utf-8") as f:
            self.manifest: dict[str, Any] = json.load(f)

        splits = self.manifest.get("splits")
        if not isinstance(splits, dict) or norm_split not in splits:
            raise ValueError(f"Cache manifest missing split metadata for '{norm_split}'.")
        split_file = splits[norm_split].get("file")
        if not isinstance(split_file, str):
            raise ValueError(f"Cache manifest missing file name for '{norm_split}'.")

        self.shard_path = self.cache_dir / split_file
        split_meta, num_events = _validate_manifest_and_split(
            self.manifest, norm_split, self.shard_path, verify_checksum
        )

        default_min, default_max = PARTITION_WINDOWS[norm_split]
        self.min_time = int(min_time) if min_time is not None else default_min
        self.max_time = int(max_time) if max_time is not None else default_max
        self.max_events = int(max_events) if max_events is not None else None
        self.chunk_rows = max(1, int(chunk_rows))
        self.num_events = num_events

        self.start_row = 0 if start_row is None else int(start_row)
        self.end_row = num_events if end_row is None else int(end_row)
        if self.start_row < 0 or self.end_row > num_events or self.start_row > self.end_row:
            raise ValueError(
                f"Invalid row slice [{self.start_row}, {self.end_row}) for split "
                f"'{norm_split}' with num_events={num_events}."
            )

        all_users: list[str] = self.manifest["users"]
        all_hosts: list[str] = self.manifest["hosts"]
        # Partition vocabulary isolation: earlier splits never expose later-split entity strings.
        if norm_split == "train" and "train_vocab_users" in self.manifest:
            u_cap = int(self.manifest["train_vocab_users"])
            h_cap = int(self.manifest["train_vocab_hosts"])
        elif norm_split == "validation" and "val_vocab_users" in self.manifest:
            u_cap = int(self.manifest["val_vocab_users"])
            h_cap = int(self.manifest["val_vocab_hosts"])
        else:
            u_cap = len(all_users)
            h_cap = len(all_hosts)

        if u_cap > len(all_users) or h_cap > len(all_hosts):
            raise ValueError("Vocabulary cap exceeds manifest entity list length.")
        self.users: list[str] = all_users[:u_cap]
        self.hosts: list[str] = all_hosts[:h_cap]
        self.metrics = StreamMetrics()

    def _open_memmap(self) -> np.memmap:
        return np.memmap(
            self.shard_path, dtype=LOGON_SHARD_DTYPE, mode="r", shape=(self.num_events,)
        )

    def _resolve_row_bounds(self, mmap: np.memmap | None = None) -> tuple[int, int, int, bool]:
        """Resolve exact contiguous [lo, hi) memmap indices for time window, slice, and cap.

        Returns:
            (eff_lo, eff_hi, skipped_out_of_bounds_before_lo, stopped_at_upper_bound)
        """
        lo = self.start_row
        hi = self.end_row
        if lo >= hi:
            return lo, hi, 0, False

        default_min, default_max = PARTITION_WINDOWS[self.split]
        skipped_before = 0
        stopped_upper = False

        if self.min_time > default_min or self.max_time < default_max:
            mm = self._open_memmap() if mmap is None else mmap
            ts_window = mm["time"][lo:hi]
            if self.min_time > default_min:
                shift_lo = int(np.searchsorted(ts_window, self.min_time, side="left"))
                skipped_before = shift_lo
                lo += shift_lo
                ts_window = mm["time"][lo:hi]
            if self.max_time < default_max and lo < hi:
                shift_hi = int(np.searchsorted(ts_window, self.max_time, side="left"))
                new_hi = lo + shift_hi
                if new_hi < hi:
                    stopped_upper = True
                hi = new_hi

        eff_hi = hi
        if self.max_events is not None:
            if self.max_events <= 0:
                eff_hi = lo
                stopped_upper = False
            elif lo + self.max_events < hi:
                eff_hi = lo + self.max_events
                stopped_upper = False

        return lo, eff_hi, skipped_before, stopped_upper

    def count_eligible_events(self) -> int:
        """Count exact number of records inside [min_time, max_time) and slice bounds."""
        if self.num_events == 0:
            return 0
        lo, eff_hi, _, _ = self._resolve_row_bounds()
        return max(0, eff_hi - lo)

    def iter_vectorized_timestamp_slices(
        self,
        max_batch_size: int | None = None,
    ) -> Iterator[VectorizedTimestampSlice]:
        """Stream zero-dataclass memmap slices grouped cleanly by exact integer timestamp."""
        if self.num_events == 0:
            return

        mmap = self._open_memmap()
        lo, eff_hi, skipped_before, stopped_upper = self._resolve_row_bounds(mmap)
        self.metrics.skipped_out_of_bounds += skipped_before
        if lo >= eff_hi:
            if stopped_upper:
                self.metrics.stopped_at_d4_boundary = True
            return

        u_cap = len(self.users)
        h_cap = len(self.hosts)
        chunk_limit = (
            max_batch_size if (max_batch_size is not None and max_batch_size > 0) else None
        )

        # Carry buffer across 500k-row chunk boundaries when a timestamp spans chunks.
        carry_ts: int | None = None
        carry_cols: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        def _emit_run(
            t_val: int,
            t_arr: np.ndarray,
            ln_arr: np.ndarray,
            u_arr: np.ndarray,
            s_arr: np.ndarray,
            d_arr: np.ndarray,
            timestamp_complete: bool,
        ) -> Iterator[VectorizedTimestampSlice]:
            n = int(t_arr.size)
            step = chunk_limit if chunk_limit is not None else n
            t_float = float(t_val)
            for s_idx in range(0, n, step):
                e_idx = min(s_idx + step, n)
                yield VectorizedTimestampSlice(
                    timestamp=t_float,
                    times=t_arr[s_idx:e_idx],
                    line_nos=ln_arr[s_idx:e_idx],
                    u_ids=u_arr[s_idx:e_idx],
                    s_ids=s_arr[s_idx:e_idx],
                    d_ids=d_arr[s_idx:e_idx],
                    is_last_for_timestamp=(timestamp_complete and e_idx == n),
                )

        try:
            for start in range(lo, eff_hi, self.chunk_rows):
                end = min(start + self.chunk_rows, eff_hi)
                chunk = mmap[start:end]
                ts = chunk["time"]
                ln = chunk["line_no"]
                u = chunk["u_id"]
                s = chunk["s_id"]
                d = chunk["d_id"]

                # Integrity checks on read slice.
                if int(u.max()) >= u_cap or max(int(s.max()), int(d.max())) >= h_cap:
                    raise ValueError(
                        f"Out-of-partition entity ID detected in {self.split} cache slice "
                        f"[{start}, {end})."
                    )

                n_chunk = int(ts.size)
                self.metrics.total_records_read += n_chunk
                self.metrics.valid_logon_events += n_chunk
                if self.metrics.first_observed_time is None:
                    self.metrics.first_observed_time = int(ts[0])
                self.metrics.last_observed_time = int(ts[-1])

                boundaries = np.flatnonzero(ts[1:] != ts[:-1]) + 1
                starts = np.concatenate(([0], boundaries))
                ends = np.concatenate((boundaries, [n_chunk]))
                continues_next = (end < eff_hi) and (int(mmap["time"][end]) == int(ts[-1]))

                n_runs = int(starts.size)
                for r_idx in range(n_runs):
                    r_s = int(starts[r_idx])
                    r_e = int(ends[r_idx])
                    run_t = int(ts[r_s])
                    t_sl = ts[r_s:r_e]
                    ln_sl = ln[r_s:r_e]
                    u_sl = u[r_s:r_e]
                    s_sl = s[r_s:r_e]
                    d_sl = d[r_s:r_e]

                    is_final_run = (r_idx == n_runs - 1) and continues_next

                    if carry_cols is not None and carry_ts is not None:
                        if run_t == carry_ts:
                            merged_t = np.concatenate((carry_cols[0], t_sl))
                            merged_ln = np.concatenate((carry_cols[1], ln_sl))
                            merged_u = np.concatenate((carry_cols[2], u_sl))
                            merged_s = np.concatenate((carry_cols[3], s_sl))
                            merged_d = np.concatenate((carry_cols[4], d_sl))
                            if is_final_run:
                                carry_cols = (merged_t, merged_ln, merged_u, merged_s, merged_d)
                                continue
                            carry_cols = None
                            carry_ts = None
                            yield from _emit_run(
                                run_t, merged_t, merged_ln, merged_u, merged_s, merged_d, True
                            )
                            continue
                        else:
                            c_t, c_ln, c_u, c_s, c_d = carry_cols
                            prev_ct = carry_ts
                            carry_cols = None
                            carry_ts = None
                            yield from _emit_run(prev_ct, c_t, c_ln, c_u, c_s, c_d, True)

                    if is_final_run:
                        carry_ts = run_t
                        # Copy trailing boundary run so it outlives chunk mmap window.
                        carry_cols = (
                            np.array(t_sl, copy=True),
                            np.array(ln_sl, copy=True),
                            np.array(u_sl, copy=True),
                            np.array(s_sl, copy=True),
                            np.array(d_sl, copy=True),
                        )
                    else:
                        yield from _emit_run(run_t, t_sl, ln_sl, u_sl, s_sl, d_sl, True)

            if carry_cols is not None and carry_ts is not None:
                c_t, c_ln, c_u, c_s, c_d = carry_cols
                yield from _emit_run(carry_ts, c_t, c_ln, c_u, c_s, c_d, True)

            if stopped_upper:
                self.metrics.stopped_at_d4_boundary = True
        finally:
            del mmap

    def __iter__(self) -> Iterator[tuple[int, AuthEvent]]:
        """Yield (line_no, AuthEvent) tuples identical to ChronologicalEventIterator."""
        users = self.users
        hosts = self.hosts
        for vec_slice in self.iter_vectorized_timestamp_slices(max_batch_size=None):
            times = vec_slice.times.tolist()
            line_nos = vec_slice.line_nos.tolist()
            u_ids = vec_slice.u_ids.tolist()
            s_ids = vec_slice.s_ids.tolist()
            d_ids = vec_slice.d_ids.tolist()
            for t, line_no, u_id, s_id, d_id in zip(
                times, line_nos, u_ids, s_ids, d_ids, strict=True
            ):
                u_str = users[u_id]
                s_str = hosts[s_id]
                d_str = hosts[d_id]
                yield (
                    line_no,
                    AuthEvent(
                        time=t,
                        src_user=u_str,
                        dst_user=u_str,
                        src_computer=s_str,
                        dst_computer=d_str,
                        auth_type="?",
                        logon_type="?",
                        orientation="LogOn",
                        result="Success",
                    ),
                )

    def iter_timestamp_batches(
        self,
        max_batch_size: int | None = None,
    ) -> Iterator[tuple[float, list[tuple[int, AuthEvent]], bool]]:
        """Stream events grouped by exact integer timestamp like ChronologicalEventIterator."""
        users = self.users
        hosts = self.hosts
        for vec_slice in self.iter_vectorized_timestamp_slices(max_batch_size=max_batch_size):
            times = vec_slice.times.tolist()
            line_nos = vec_slice.line_nos.tolist()
            u_ids = vec_slice.u_ids.tolist()
            s_ids = vec_slice.s_ids.tolist()
            d_ids = vec_slice.d_ids.tolist()
            chunk: list[tuple[int, AuthEvent]] = []
            for t, line_no, u_id, s_id, d_id in zip(
                times, line_nos, u_ids, s_ids, d_ids, strict=True
            ):
                u_str = users[u_id]
                s_str = hosts[s_id]
                d_str = hosts[d_id]
                chunk.append(
                    (
                        line_no,
                        AuthEvent(
                            time=t,
                            src_user=u_str,
                            dst_user=u_str,
                            src_computer=s_str,
                            dst_computer=d_str,
                            auth_type="?",
                            logon_type="?",
                            orientation="LogOn",
                            result="Success",
                        ),
                    )
                )
            yield vec_slice.timestamp, chunk, vec_slice.is_last_for_timestamp


def resolve_vectorized_slice_entities(
    tracker: Any,
    cache_users: list[str],
    cache_hosts: list[str],
    cache_to_tracker_u: np.ndarray,
    cache_to_tracker_h: np.ndarray,
    vec_slice: VectorizedTimestampSlice,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Map cached entity IDs to chronological tracker IDs and stage events cleanly.

    Preserves exact chronological ``tracker.indexer`` ID assignment order as row-by-row
    ingestion (``intern_user``, ``intern_host(src)``, ``intern_host(dst)``) while skipping
    dictionary lookups for already-interned entities and avoiding AuthEvent allocation.
    """
    u_cids = vec_slice.u_ids
    s_cids = vec_slice.s_ids
    d_cids = vec_slice.d_ids

    u_tids = cache_to_tracker_u[u_cids]
    if bool(np.any(u_tids < 0)):
        intern_user = tracker.indexer.intern_user
        for idx in np.flatnonzero(u_tids < 0).tolist():
            cid = int(u_cids[idx])
            tid = int(cache_to_tracker_u[cid])
            if tid < 0:
                tid = intern_user(cache_users[cid])
                cache_to_tracker_u[cid] = tid
            u_tids[idx] = tid

    s_tids = cache_to_tracker_h[s_cids]
    d_tids = cache_to_tracker_h[d_cids]
    if bool(np.any(s_tids < 0)) or bool(np.any(d_tids < 0)):
        intern_host = tracker.indexer.intern_host
        unseen_rows = np.flatnonzero((s_tids < 0) | (d_tids < 0)).tolist()
        for idx in unseen_rows:
            if s_tids[idx] < 0:
                cid_s = int(s_cids[idx])
                tid_s = int(cache_to_tracker_h[cid_s])
                if tid_s < 0:
                    tid_s = intern_host(cache_hosts[cid_s])
                    cache_to_tracker_h[cid_s] = tid_s
                s_tids[idx] = tid_s
            if d_tids[idx] < 0:
                cid_d = int(d_cids[idx])
                tid_d = int(cache_to_tracker_h[cid_d])
                if tid_d < 0:
                    tid_d = intern_host(cache_hosts[cid_d])
                    cache_to_tracker_h[cid_d] = tid_d
                d_tids[idx] = tid_d

    u_strs = [cache_users[int(cid)] for cid in u_cids.tolist()]
    s_strs = [cache_hosts[int(cid)] for cid in s_cids.tolist()]
    d_strs = [cache_hosts[int(cid)] for cid in d_cids.tolist()]

    ts_val = vec_slice.timestamp
    stage_event = tracker.stage_event
    for u_str, s_str, d_str in zip(u_strs, s_strs, d_strs, strict=True):
        stage_event(t=ts_val, user=u_str, src_host=s_str, dst_host=d_str)

    return u_tids, s_tids, d_tids, u_strs, s_strs, d_strs


def build_training_anchors_from_slice(
    tracker: Any,
    vec_slice: VectorizedTimestampSlice,
    u_tids: np.ndarray,
    s_tids: np.ndarray,
    d_tids: np.ndarray,
    u_strs: list[str],
    s_strs: list[str],
    d_strs: list[str],
) -> list[TrainingAnchor]:
    """Construct TrainingAnchor instances directly from a resolved binary slice."""
    t_float = vec_slice.timestamp
    t_int = int(t_float)
    tracker_id = tracker.tracker_instance_id
    gen = tracker.committed_generation
    prov = {
        "tracker_instance_id": tracker_id,
        "committed_generation": gen,
    }
    return [
        TrainingAnchor(
            query_time=t_float,
            user=u_s,
            src_host=s_s,
            dst_host=d_s,
            user_id=u_id,
            src_host_id=s_id,
            dst_host_id=d_id,
            event_id=f"auth_{t_int}_{u_s}_{s_s}_{d_s}_{ln}",
            line_no=ln,
            provenance=dict(prov),
        )
        for u_s, s_s, d_s, u_id, s_id, d_id, ln in zip(
            u_strs,
            s_strs,
            d_strs,
            u_tids.tolist(),
            s_tids.tolist(),
            d_tids.tolist(),
            vec_slice.line_nos.tolist(),
            strict=True,
        )
    ]


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "LOGON_SHARD_DTYPE",
    "PARTITION_WINDOWS",
    "SUPPORTED_CACHE_SCHEMA_VERSIONS",
    "BinaryEventBatchIterator",
    "ShardBuildSummary",
    "VectorizedTimestampSlice",
    "build_d4_event_shards",
    "build_training_anchors_from_slice",
    "resolve_vectorized_slice_entities",
]
