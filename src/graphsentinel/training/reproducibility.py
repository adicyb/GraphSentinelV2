"""Deterministic seed control and reproducibility utilities for GraphSentinel training.

Implements Phase 4.4 reproducibility controls under Methodological Decision D4:
- Comprehensive seeding across Python, NumPy, PyTorch CPU, and PyTorch CUDA.
- Deterministic CuDNN and algorithmic execution controls with documented non-deterministic caveats.
- Full RNG state snapshot capture and restoration for seamless checkpoint resume.
- Environment provenance extraction (system, library versions, hardware capabilities).
"""

from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class SeedState:
    """Snapshot of applied deterministic random seeds."""

    seed: int
    deterministic: bool
    cuda_available: bool
    torch_version: str
    cuda_version: str | None


def set_seed(seed: int = 42, deterministic: bool = True) -> SeedState:
    """Configure deterministic random seeds across all active runtimes.

    Args:
        seed: Master random seed (default: 42).
        deterministic: Whether to enforce deterministic CUDA / algorithmic operations.

    Returns:
        SeedState summary token.
    """
    # 1. Python built-in random and hash seed
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 2. NumPy random seed
    np.random.seed(seed)

    # 3. PyTorch CPU seed
    torch.manual_seed(seed)

    # 4. PyTorch CUDA seeds
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 5. Algorithmic and CuDNN determinism
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Set deterministic algorithms with warn_only=True to prevent crashes on sparse ops
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    return SeedState(
        seed=seed,
        deterministic=deterministic,
        cuda_available=cuda_available,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda if cuda_available else None,
    )


def capture_rng_state() -> dict[str, Any]:
    """Capture current random number generator states across all runtimes."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state_dict: dict[str, Any]) -> None:
    """Restore random number generator states from a captured snapshot."""
    if "python" in state_dict:
        random.setstate(state_dict["python"])
    if "numpy" in state_dict:
        np.random.set_state(state_dict["numpy"])
    if "torch_cpu" in state_dict:
        cpu_state = state_dict["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.cpu()
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state_dict and torch.cuda.is_available():
        cuda_states = state_dict["torch_cuda"]
        if isinstance(cuda_states, list):
            cuda_states = [
                s.cpu() if isinstance(s, torch.Tensor) else s for s in cuda_states
            ]
        elif isinstance(cuda_states, torch.Tensor):
            cuda_states = cuda_states.cpu()
        torch.cuda.set_rng_state_all(cuda_states)


def get_environment_provenance() -> dict[str, Any]:
    """Extract environment metadata, software versions, and hardware specifications."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if cuda_available
        else 0.0
    )

    try:
        import torch_geometric

        pyg_version = torch_geometric.__version__
    except ImportError:
        pyg_version = "unknown"

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "pyg_version": pyg_version,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
