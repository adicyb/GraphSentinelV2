"""Unit tests for deterministic seed control and reproducibility utilities."""

from __future__ import annotations

import random

import numpy as np
import torch

from graphsentinel.training.reproducibility import (
    capture_rng_state,
    get_environment_provenance,
    restore_rng_state,
    set_seed,
)


def test_set_seed_controls_all_runtimes() -> None:
    """set_seed produces identical random draws across Python, NumPy, and PyTorch."""
    set_seed(42, deterministic=True)
    py_val1 = random.random()
    np_val1 = float(np.random.rand())
    torch_val1 = float(torch.rand(1).item())

    # Re-seed with 42
    set_seed(42, deterministic=True)
    py_val2 = random.random()
    np_val2 = float(np.random.rand())
    torch_val2 = float(torch.rand(1).item())

    assert py_val1 == py_val2
    assert np_val1 == np_val2
    assert torch_val1 == torch_val2


def test_capture_and_restore_rng_state() -> None:
    """Captured RNG state restores exact progression across all generators."""
    set_seed(12345, deterministic=True)

    # Advance generators
    _ = random.random()
    _ = np.random.rand()
    _ = torch.rand(2, 2)

    # Capture state
    saved_state = capture_rng_state()

    # Generate reference values
    ref_py = random.random()
    ref_np = float(np.random.rand())
    ref_torch = torch.rand(3)

    # Advance further
    _ = random.random()
    _ = np.random.rand()

    # Restore state
    restore_rng_state(saved_state)

    res_py = random.random()
    res_np = float(np.random.rand())
    res_torch = torch.rand(3)

    assert ref_py == res_py
    assert ref_np == res_np
    assert torch.equal(ref_torch, res_torch)


def test_environment_provenance() -> None:
    """Provenance dictionary includes necessary environment and hardware metadata."""
    prov = get_environment_provenance()
    assert "platform" in prov
    assert "python_version" in prov
    assert "torch_version" in prov
    assert "cuda_available" in prov
    assert "device_name" in prov
    assert "deterministic_algorithms_enabled" in prov


def test_collect_software_versions_reports_pyg_lazily(monkeypatch: object) -> None:
    """collect_software_versions reports torch_geometric cleanly without module-level import."""
    import builtins
    import subprocess
    import sys

    import torch_geometric

    from graphsentinel.utils.provenance import collect_software_versions

    versions = collect_software_versions()
    assert versions["torch_geometric"] == str(torch_geometric.__version__)

    # Fresh interpreter check: importing provenance module must not load torch_geometric.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, graphsentinel.schema, graphsentinel.utils.provenance; "
            "assert 'torch_geometric' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0

    import ast
    from pathlib import Path

    prov_path = Path(__file__).resolve().parents[2] / "src/graphsentinel/utils/provenance.py"
    tree = ast.parse(prov_path.read_text(encoding="utf-8"))
    top_level_imports = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for imp in top_level_imports:
        names = [alias.name for alias in imp.names]
        assert not any("torch_geometric" in n for n in names)
        if isinstance(imp, ast.ImportFrom) and imp.module:
            assert "torch_geometric" not in imp.module

    # Guarded ImportError fallback returns explicit 'unavailable' string.
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch_geometric":
            raise ImportError("simulated missing torch_geometric")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)  # type: ignore[attr-defined]
    fallback_versions = collect_software_versions()
    assert fallback_versions["torch_geometric"] == "unavailable"
