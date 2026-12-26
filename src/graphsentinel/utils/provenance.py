"""Reproducibility, provenance, checksum, and resource telemetry utilities."""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_peak_ram_mb() -> float:
    """Return process peak resident set size (RSS) in megabytes."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return float(rusage.ru_maxrss) / 1024.0


def collect_software_versions() -> dict[str, str]:
    """Collect Python and core numerical/ML library versions for provenance."""
    try:
        import torch_geometric

        pyg_version = str(getattr(torch_geometric, "__version__", "unknown"))
    except ImportError:
        pyg_version = "unavailable"

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_geometric": pyg_version,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }


def collect_resource_telemetry() -> dict[str, Any]:
    """Collect host peak RSS and CUDA memory telemetry when available."""
    cuda_avail = torch.cuda.is_available()
    telemetry: dict[str, Any] = {
        "peak_ram_mb": round(get_peak_ram_mb(), 2),
        "cuda_available": cuda_avail,
        "cuda_allocated_mb": 0.0,
        "cuda_reserved_mb": 0.0,
        "cuda_peak_allocated_mb": 0.0,
    }
    if cuda_avail:
        telemetry["cuda_allocated_mb"] = round(
            float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 2
        )
        telemetry["cuda_reserved_mb"] = round(
            float(torch.cuda.memory_reserved()) / (1024.0 * 1024.0), 2
        )
        telemetry["cuda_peak_allocated_mb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2
        )
    return telemetry


def compute_file_sha256(path: Path | str, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using bounded streaming reads."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_json_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def write_json_atomic(path: Path | str, payload: dict[str, Any]) -> Path:
    """Atomically serialize dictionary as formatted JSON to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(target)
    return target


def get_path_size_bytes(path: Path | str) -> int:
    """Return file size in bytes (or sum of file sizes if directory), 0 if missing."""
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
