# Environment Specification

**Status**: ACTIVE  
**Last Updated**: 2026-10-29  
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

## 3. Installed Packages and Pinned Versions

The core non-deep-learning dependencies and their transitives installed in `.venv` (mirrored from `requirements-lock.txt`):

| Package Name | Installed Version |
| :--- | :--- |
| `annotated-types` | `0.8.0` |
| `cloudpickle` | `3.1.2` |
| `contourpy` | `1.4.0` |
| `coverage` | `7.17.0` |
| `cycler` | `0.12.1` |
| `fonttools` | `4.68.0` |
| `iniconfig` | `2.3.1` |
| `joblib` | `1.6.0` |
| `kiwisolver` | `1.5.1` |
| `matplotlib` | `3.11.2` |
| `narwhals` | `2.28.0` |
| `networkx` | `3.7` |
| `numpy` | `2.5.4` |
| `packaging` | `26.3` |
| `pandas` | `3.1.0` |
| `pillow` | `13.0.0` |
| `pluggy` | `1.7.0` |
| `pydantic` | `2.14.1` |
| `pydantic-core` | `2.50.1` |
| `pygments` | `2.21.0` |
| `pyparsing` | `3.3.3` |
| `pytest` | `9.2.0` |
| `pytest-cov` | `7.1.0` |
| `python-dateutil` | `3.0.0` |
| `pyyaml` | `6.0.3` |
| `ruff` | `0.17.3` |
| `scikit-learn` | `1.9.1` |
| `scipy` | `1.18.1` |
| `six` | `1.17.0` |
| `threadpoolctl` | `3.7.0` |
| `typing-extensions` | `4.16.0` |
| `typing-inspection` | `0.4.4` |
| `tzdata` | `2026.6` |

---

## 4. Environment Reproduction Commands

To recreate this virtual environment from scratch:

```bash
# 1. Create the isolated Python 3.12 virtual environment
uv venv --python 3.12 .venv

# 2. Install pinned dependencies from the lock file
uv pip install --python .venv/bin/python -r requirements-lock.txt
```

Alternatively, to install direct core dependencies directly without the lock file:
```bash
uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn networkx pydantic pyyaml joblib matplotlib pytest pytest-cov ruff
```

---

## 5. Deep Learning and Graph Stack (Installed 2026-10-29)

- **PyTorch**: `2.15.0+cu132`
- **PyTorch Geometric**: `2.8.1`
- **torch.version.cuda**: `13.2`
- **NVIDIA Driver Version**: `595.99.02` (GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB)
- **Not yet installed**: Streamlit, Plotly (pending UI phase)
- **Deferred sampling extensions**: `pyg-lib`, `torch-sparse` (deferred until needed)

