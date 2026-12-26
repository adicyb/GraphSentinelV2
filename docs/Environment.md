# Environment Specification

**Status**: ACTIVE  
**Last Updated**: 2026-12-26  
**Purpose**: Document the operating system baseline, isolated Python 3.12 project environment, installed core dependencies, and exact reproduction instructions.

---

## 1. Host System Baseline
- **Operating System**: Ubuntu 26.04.1 LTS (Codename: resolute)
- **Kernel**: 7.0.0-38-generic
- **System Python**: 3.14.4 (located at `/usr/bin/python3`, completely untouched)

### Verified Hardware (from nvidia-smi and OS reports on 2026-10-29)
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU with 4096 MiB VRAM and driver 595.99.02 (CUDA Version: 13.2)
- **CPU**: 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 logical threads)
- **Memory**: 14 GiB RAM (and 4.0 GiB swap space) as reported by the OS

---

## 2. Project Virtual Environment
- **Project Python Version**: Python 3.12.16
- **Project Python Path**: `<project-root>/.venv/bin/python`
- **Installation Method**: Created via `uv` (v0.13.6) managing an isolated, standalone CPython 3.12 virtual environment. The system Python environment remains unmodified.
- **Python Version Selection Rationale**: Python 3.12 was chosen as the conservative, widely supported version; PyTorch 2.15 requires Python 3.11 or newer; PyG's documentation lists Python 3.10 to 3.14; support of the complete stack on 3.14 was NOT verified by us.

---

## 3. Active Runtime Dependencies & Installed Workstation Snapshot

The table below lists the installed versions observed in `.venv` alongside the declared portable minimum bounds in [pyproject.toml](../pyproject.toml) and [requirements.txt](../requirements.txt). **Installed `.venv` versions reflect the verified local workstation snapshot (`requirements-lock.txt` + active Phase 7.4 runtime dependencies `jinja2` and `psutil`), NOT universal pinned requirements** — portable installations satisfy the minimum version bounds only.

| Package Name | Installed Version (`.venv` Snapshot) | Portable Minimum (`pyproject.toml` / `requirements.txt`) |
| :--- | :--- | :--- |
| `annotated-types` | `0.8.0` | `—` *(transitive)* |
| `cloudpickle` | `3.1.2` | `—` *(transitive)* |
| `contourpy` | `1.4.0` | `—` *(plotting / transitive)* |
| `coverage` | `7.17.0` | `—` *(dev / reporting)* |
| `cycler` | `0.12.1` | `—` *(plotting / transitive)* |
| `fonttools` | `4.68.0` | `—` *(plotting / transitive)* |
| `iniconfig` | `2.3.1` | `—` *(transitive)* |
| `jinja2` | `3.1.6` | `>=3.1` *(active runtime; dashboard)* |
| `joblib` | `1.6.0` | `—` *(transitive)* |
| `kiwisolver` | `1.5.1` | `—` *(plotting / transitive)* |
| `matplotlib` | `3.11.2` | `—` *(optional analysis scripts)* |
| `narwhals` | `2.28.0` | `—` *(transitive)* |
| `networkx` | `3.7` | `—` *(transitive / graph diagnostics)* |
| `numpy` | `2.5.4` | `>=2.0` *(active runtime)* |
| `packaging` | `26.3` | `—` *(transitive)* |
| `pandas` | `3.1.0` | `—` *(optional analysis scripts)* |
| `pillow` | `13.0.0` | `—` *(transitive)* |
| `pluggy` | `1.7.0` | `—` *(transitive)* |
| `psutil` | `7.2.2` | `>=7.0` *(active runtime; memory provenance)* |
| `pydantic` | `2.14.1` | `—` *(transitive)* |
| `pydantic-core` | `2.50.1` | `—` *(transitive)* |
| `pygments` | `2.21.0` | `—` *(transitive)* |
| `pyparsing` | `3.3.3` | `—` *(transitive)* |
| `pytest` | `9.2.0` | `>=8.0` *(`[project.optional-dependencies] dev`)* |
| `pytest-cov` | `7.1.0` | `—` *(optional coverage plugin)* |
| `python-dateutil` | `3.0.0` | `—` *(transitive)* |
| `pyyaml` | `6.0.3` | `>=6.0` *(active runtime; configs)* |
| `ruff` | `0.17.3` | `>=0.15` *(`[project.optional-dependencies] dev`)* |
| `scikit-learn` | `1.9.1` | `>=1.5` *(active runtime; baselines)* |
| `scipy` | `1.18.1` | `—` *(transitive)* |
| `six` | `1.17.0` | `—` *(transitive)* |
| `threadpoolctl` | `3.7.0` | `—` *(transitive)* |
| `typing-extensions` | `4.16.0` | `—` *(transitive)* |
| `typing-inspection` | `0.4.4` | `—` *(transitive)* |
| `tzdata` | `2026.6` | `—` *(transitive)* |

---

## 4. Environment Reproduction Commands

For portable CPU or host-appropriate PyTorch setups using [pyproject.toml](../pyproject.toml) and [requirements.txt](../requirements.txt):

```bash
# 1. Create the isolated Python 3.12 virtual environment
uv venv --python 3.12 .venv

# 2. Development installation (editable GraphSentinel package + runtime + pytest/ruff dev tools)
uv pip install --python .venv/bin/python -e ".[dev]"
```

*(When `.venv` is activated, `uv pip install -e ".[dev]"` works directly. For a **runtime-only** installation without development tools, run `uv pip install --python .venv/bin/python -r requirements.txt` or `uv pip install --python .venv/bin/python -e .`.)*

To reproduce the exact archived Linux + CUDA 13.2 research workstation package versions instead:
```bash
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

---

## 5. Deep Learning and Graph Stack (Installed Snapshot)

- **PyTorch**: `2.15.0+cu132` *(portable minimum in `pyproject.toml` / `requirements.txt`: `torch>=2.10`)*
- **PyTorch Geometric**: `2.8.1` *(portable minimum in `pyproject.toml` / `requirements.txt`: `torch-geometric>=2.6`)*
- **torch.version.cuda**: `13.2`
- **NVIDIA Driver Version**: `595.99.02` (GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB)
- **Dashboard Stack (Phase 7.4)**: Python standard library `http.server` + `Jinja2` (`3.1.6`, portable minimum `>=3.1`), rendered locally over `127.0.0.1` (no Streamlit or Plotly dependencies)
- **Deferred sampling extensions**: `pyg-lib`, `torch-sparse` (not required; custom causal CSR `HeteroNeighborSampler` is used)

