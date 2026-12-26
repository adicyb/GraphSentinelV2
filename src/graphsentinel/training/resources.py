"""Hardware resource monitoring and VRAM safety controls for GraphSentinel training.

Implements Phase 4.4 resource safety tailored for the target hardware:
- NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB physical VRAM, 3.5 GB safety threshold).
- Usable system RAM (~14 GB usable).
- Accurate tracking of allocated, reserved, and peak CUDA VRAM.
- Proactive out-of-memory prevention and descriptive failure diagnostics.
- Graceful cache cleanup and peak stat resets.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import psutil
import torch


@dataclass(frozen=True)
class MemorySnapshot:
    """Snapshot of host system RAM and GPU VRAM utilization."""

    timestamp: float
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float
    cuda_allocated_gb: float
    cuda_max_allocated_gb: float
    cuda_reserved_gb: float
    cuda_max_reserved_gb: float
    cuda_total_gb: float

    def to_dict(self) -> dict[str, Any]:
        """Convert snapshot to dictionary."""
        return {
            "timestamp": round(self.timestamp, 2),
            "ram_used_gb": round(self.ram_used_gb, 3),
            "ram_total_gb": round(self.ram_total_gb, 3),
            "ram_percent": round(self.ram_percent, 1),
            "cuda_allocated_gb": round(self.cuda_allocated_gb, 4),
            "cuda_max_allocated_gb": round(self.cuda_max_allocated_gb, 4),
            "cuda_reserved_gb": round(self.cuda_reserved_gb, 4),
            "cuda_max_reserved_gb": round(self.cuda_max_reserved_gb, 4),
            "cuda_total_gb": round(self.cuda_total_gb, 3),
        }


class ResourceMonitor:
    """Monitors system memory and enforces GPU VRAM safety envelopes."""

    def __init__(
        self,
        device: str | torch.device = "cuda",
        max_vram_gb: float = 3.5,
        max_ram_percent: float = 95.0,
    ) -> None:
        """Initialize resource monitor with specified hardware thresholds.

        Args:
            device: Target execution device.
            max_vram_gb: Safety limit for GPU VRAM in GB (default: 3.5 GB).
            max_ram_percent: Safety limit for host system RAM percentage (default: 95.0%).
        """
        self.device = torch.device(device) if isinstance(device, str) else device
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.max_vram_gb = max_vram_gb
        self.max_ram_percent = max_ram_percent

    def take_snapshot(self) -> MemorySnapshot:
        """Capture current RAM and GPU memory metrics."""
        # Host RAM
        vmem = psutil.virtual_memory()
        ram_used = vmem.used / (1024**3)
        ram_total = vmem.total / (1024**3)
        ram_percent = vmem.percent

        # GPU VRAM
        cuda_alloc = 0.0
        cuda_max_alloc = 0.0
        cuda_reserved = 0.0
        cuda_max_reserved = 0.0
        cuda_total = 0.0

        if self.is_cuda:
            dev_idx = self.device.index or 0
            cuda_alloc = torch.cuda.memory_allocated(dev_idx) / (1024**3)
            cuda_max_alloc = torch.cuda.max_memory_allocated(dev_idx) / (1024**3)
            cuda_reserved = torch.cuda.memory_reserved(dev_idx) / (1024**3)
            cuda_max_reserved = torch.cuda.max_memory_reserved(dev_idx) / (1024**3)
            cuda_total = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)

        return MemorySnapshot(
            timestamp=time.time(),
            ram_used_gb=ram_used,
            ram_total_gb=ram_total,
            ram_percent=ram_percent,
            cuda_allocated_gb=cuda_alloc,
            cuda_max_allocated_gb=cuda_max_alloc,
            cuda_reserved_gb=cuda_reserved,
            cuda_max_reserved_gb=cuda_max_reserved,
            cuda_total_gb=cuda_total,
        )

    def check_memory_safety(self) -> MemorySnapshot:
        """Verify memory utilization is within safety limits.

        Raises:
            torch.cuda.OutOfMemoryError: If GPU VRAM exceeds max_vram_gb safety ceiling.
            MemoryError: If host RAM utilization exceeds max_ram_percent.

        Returns:
            Current MemorySnapshot.
        """
        snap = self.take_snapshot()

        if self.is_cuda and snap.cuda_reserved_gb > self.max_vram_gb:
            raise torch.cuda.OutOfMemoryError(
                f"VRAM safety ceiling exceeded: reserved {snap.cuda_reserved_gb:.2f} GB > "
                f"max safety limit {self.max_vram_gb:.2f} GB "
                f"(Total physical: {snap.cuda_total_gb:.2f} GB). "
                "Halting batch processing to prevent GPU driver lockup."
            )

        if snap.ram_percent > self.max_ram_percent:
            raise MemoryError(
                f"Host RAM threshold exceeded: {snap.ram_percent:.1f}% > "
                f"max limit {self.max_ram_percent:.1f}% "
                f"({snap.ram_used_gb:.1f}/{snap.ram_total_gb:.1f} GB)."
            )

        return snap

    def empty_cache(self) -> None:
        """Release unused cached GPU memory and reset peak tracking."""
        if self.is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device.index or 0)

    def format_summary(self, snapshot: MemorySnapshot | None = None) -> str:
        """Format current resource status into a readable string."""
        snap = snapshot or self.take_snapshot()
        parts = [
            f"RAM: {snap.ram_used_gb:.1f}/{snap.ram_total_gb:.1f} GB ({snap.ram_percent:.0f}%)"
        ]
        if self.is_cuda:
            alloc_mb = snap.cuda_allocated_gb * 1024
            peak_mb = snap.cuda_max_allocated_gb * 1024
            res_mb = snap.cuda_reserved_gb * 1024
            parts.append(
                f"VRAM Alloc: {alloc_mb:.0f} MB (Peak: {peak_mb:.0f} MB), Reserved: {res_mb:.0f} MB"
            )
        return " | ".join(parts)
