"""Unit tests for resource monitoring and memory safety controls."""

from __future__ import annotations

import pytest
import torch

from graphsentinel.training.resources import ResourceMonitor


def test_resource_monitor_snapshot() -> None:
    """ResourceMonitor takes valid memory snapshot of RAM and VRAM."""
    monitor = ResourceMonitor(device="cpu")
    snap = monitor.take_snapshot()

    assert snap.ram_total_gb > 0.0
    assert snap.ram_used_gb > 0.0
    assert 0.0 <= snap.ram_percent <= 100.0

    # CPU monitor should report 0 CUDA allocation
    assert snap.cuda_allocated_gb == 0.0
    assert isinstance(monitor.format_summary(snap), str)


def test_resource_monitor_safety_thresholds() -> None:
    """Safety checks trigger MemoryError when thresholds are intentionally breached."""
    # Breached RAM percent limit
    monitor_ram_fail = ResourceMonitor(device="cpu", max_ram_percent=0.0001)
    with pytest.raises(MemoryError, match="Host RAM threshold exceeded"):
        monitor_ram_fail.check_memory_safety()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on host")
def test_resource_monitor_cuda_tracking() -> None:
    """ResourceMonitor tracks actual allocated CUDA memory on GPU."""
    monitor = ResourceMonitor(device="cuda", max_vram_gb=3.5)
    monitor.empty_cache()

    snap_before = monitor.take_snapshot()

    # Allocate tensor on GPU
    t = torch.zeros((1024, 1024, 32), device="cuda", dtype=torch.float32)  # ~128 MB
    snap_after = monitor.take_snapshot()

    assert snap_after.cuda_allocated_gb > snap_before.cuda_allocated_gb
    del t
    monitor.empty_cache()
