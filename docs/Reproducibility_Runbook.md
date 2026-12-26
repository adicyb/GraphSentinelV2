# GraphSentinel Reproducibility & Artifact Restoration Runbook

**Status:** Active (Phase 9.5)  
**Scope:** Strictly D4 Training (`[0, 691200)`) and D4 Validation (`[691200, 1036800)`) workflows and offline artifact restoration.  
**Protected Boundary:** The held-out D4 Test partition (`[1036800, 1296000)`) remains quarantined and unevaluated.

---

## Quick Decision Guide

Choose one of two workflows depending on your goal on a clean Git clone:

1. **Workflow A — Portable Artifact Restoration & Checkpoint Validation (~10 MB bundle, no LANL dataset needed):**  
   Restores the frozen `edge_standardizer.pt`, GraphSAGE Epoch 1, GATv2 Epoch 1/2, and Phase 5.3 classical baseline artifacts cleanly to their default repository paths so `graphsentinel validate`, `status`, `score`, `replay`, `explain`, `dashboard`, and the synthetic dashboard demo work immediately.
2. **Workflow B — Full Experiment Reproduction from Raw LANL Telemetry (11.25 GB archive, multi-day GPU training):**  
   Rebuilds shards, edge standardizer, GNN checkpoints, classical baselines, and D4 Validation metrics from raw LANL files.

> [!NOTE]
> **Integrity vs. Provenance**
> Archive SHA-256 verification establishes that restored bytes match recorded manifest sizes and digests; checksums verify integrity only and do **not** independently prove how model weights were originally trained.

> [!NOTE]
> **Standalone Script `FutureWarning` Behaviour**
> Standalone helper scripts under `scripts/` that import PyTorch Geometric (`torch_geometric`) may emit PyTorch `2.15`'s benign `torch.jit.script` `FutureWarning` on `stderr`. This warning is **not** an execution failure; the scoped warning filter applies specifically inside the `graphsentinel` CLI entrypoint (`src/graphsentinel/cli.py`), and callers should not enable global warning suppression or alter Python warning configuration.

---

## Workflow A: Portable Artifact Restoration & Validation

### A.1 Bundle Contents & Authoritative Digests
The portable bundle (`graphsentinel-d4-artifacts-v1.tar.gz`) contains strictly seven non-dataset files (`10,001,712` bytes uncompressed) and zero raw LANL or Test-partition files:

| Relative Destination Path | Kind | Schema / Config | Size (Bytes) | Authoritative SHA-256 |
|---|---|---|---:|---|
| `models/edge_standardizer.pt` | Edge scaler | Schema `1.0` (`train_end_time=691200.0`, `seed=42`) | `6,259` | `ff98018b5c86a60c4251f6894d8b71e3855071305b780282aa933c68897d5138` |
| `local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/checkpoints/checkpoint_best.pt` | GNN checkpoint | Schema `1.4` (`configs/graphsage_train.yaml`, Ep 1) | `1,197,875` | `ddc07bfb87b09ef15a41c93524d9d59925d8d7c8fdd17f366e53965dcf905930` |
| `local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/checkpoints/checkpoint_best.pt` | GNN checkpoint | Schema `1.4` (`configs/gat_train.yaml`, Ep 1) | `1,852,451` | `335384087a14f8e8676220caac4b9503703a80cc9a1c443f8019cfd471a486f3` |
| `local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt` | GNN checkpoint | Schema `1.4` (`configs/gat_train.yaml`, Ep 2) | `1,853,539` | `db0a9cca6507c884398aebaff079ca3d42b3de8c2f5a1f2f93f99f724dbfa310` |
| `artifacts/phase5_3/models/first_seen_edge.pkl` | Baseline | Phase 5.3 (`logon_only=True`, `seed=42`) | `3,956,111` | `66f7ae589a9c694f165ba2528972b4c8d87b6655a1e1f9989bb072fcc09292b3` |
| `artifacts/phase5_3/models/isolation_forest.pkl` | Baseline | Phase 5.3 (`logon_only=True`, `seed=42`) | `832,539` | `c884a4c581e2d48f35df8c66cc097abbe42fb66019a35bc3fc221b277d2e1003` |
| `artifacts/phase5_3/models/one_class_svm.pkl` | Baseline | Phase 5.3 (`logon_only=True`, `seed=42`) | `302,938` | `50440a09819fbf32ad604d0946201b46b5864d8fbb88600ebf78a997de453089` |

### A.2 Packing, Verifying & Safely Restoring a Bundle
On a host that already holds the artifacts (for archival/transfer without external hosting assumptions):
```bash
.venv/bin/python scripts/artifact_bundle.py --format json pack \
  --repo-root . \
  --output /tmp/graphsentinel-d4-artifacts-v1.tar.gz \
  --write-sidecar-sums
```

On a clean Git clone (stages into a temporary directory, rejects path traversal / absolute paths / symlinks / hardlinks / non-allowlisted files, verifies exact sizes and SHA-256 digests before placement, refuses overwrites unless `--overwrite` is supplied, and rolls back atomically on error):
```bash
.venv/bin/python scripts/artifact_bundle.py --format text verify \
  --archive /path/to/graphsentinel-d4-artifacts-v1.tar.gz

.venv/bin/python scripts/artifact_bundle.py --format text extract \
  --archive /path/to/graphsentinel-d4-artifacts-v1.tar.gz \
  --dest .
```

### A.3 Post-Restoration Checkpoint Validation
Verify all three production checkpoints against `models/edge_standardizer.pt` and run the synthetic pre-Test dashboard demo:
```bash
.venv/bin/graphsentinel --format json validate \
  --checkpoint local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt --device cpu

.venv/bin/graphsentinel --format json validate \
  --checkpoint local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt --device cpu

.venv/bin/graphsentinel --format json validate \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt --device cpu

.venv/bin/graphsentinel --format json status \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt

# Optional bounded synthetic demonstration (writes no research metrics; pre-Test synthetic telemetry only)
.venv/bin/python scripts/run_synthetic_dashboard_demo.py --output-dir local/demo/synthetic_preview
.venv/bin/graphsentinel --format json dashboard --check-only --run-dir local/demo/synthetic_preview
```

---

## Workflow B: Full Experiment Reproduction (D4 Validation Only)

Every command below executes against D4 Training (`[0, 691200)`) and D4 Validation (`[691200, 1036800)`) only.

### Step 1: LANL Acquisition, Checksum Verification & Stream Validation
Download the five raw LANL archives into `data/raw/lanl/` per [Dataset_Provenance.md](Dataset_Provenance.md), mark them read-only, and audit schemas:
```bash
(cd data/raw/lanl && sha256sum -c SHA256SUMS.txt)
.venv/bin/python scripts/validate_data.py \
  --source all --data-dir data/raw/lanl --out-dir artifacts/validation_full
```
*(Outputs: `artifacts/validation_full/{auth,dns,flows,proc}_validation_report.json`. Downstream models consume `auth` only; `dns`, `flows`, and `proc` terminate after schema validation.)*

### Step 2: Build Verified D4 Binary `LogOn` Shards
Builds little-endian 24-byte shards (`train_logon_d4.bin`, `val_logon_d4.bin`, `test_logon_d4.bin`) and `vocab_manifest.json` cleanly inside `data/processed/d4_logon_cache/`:
```bash
.venv/bin/python scripts/build_d4_shards.py \
  --auth-path data/raw/lanl/auth.txt.gz \
  --cache-dir data/processed/d4_logon_cache \
  --chunk-rows 250000 \
  --format text
```
*(Pass `--overwrite` to rebuild an existing cache directory. `fit_edge_standardizer.py`, `train_gnn.py`, and `evaluate_gnn.py` also support streaming directly from `--auth-path` if you skip shard caching, at higher runtime cost.)*

### Step 3: Fit D4 Training-Only Edge Standardizer
Fits edge feature standardization strictly on `t in [0, 691200)` (`seed=42`, `fanout=[15, 10]`, `num_samples=25000`):
```bash
.venv/bin/python scripts/fit_edge_standardizer.py \
  --auth-path data/raw/lanl/auth.txt.gz \
  --stream-cache-dir data/processed/d4_logon_cache \
  --output-path models/edge_standardizer.pt \
  --num-samples 25000 \
  --seed 42 \
  --fanout 15 10 \
  --train-end-time 691200
```

### Step 4: GraphSAGE Epoch 1 Training & Validation Evaluation
Uses `configs/graphsage_train.yaml` (`seed: 42`, `deterministic: true`, `fanout: [15, 10]`, `e_subbatch_target: 90000`, `use_amp: false`, `device: cuda`):
```bash
.venv/bin/python scripts/train_gnn.py \
  --config configs/graphsage_train.yaml \
  --stream-cache-dir data/processed/d4_logon_cache \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --standardizer-path models/edge_standardizer.pt \
  --output-dir local/runs/phase6_4_0_graphsage \
  --run-id graphsage_ep1_gate \
  --stop-after-epoch 1 \
  --save-train-end-state local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/train_end_tracker.pt

.venv/bin/python scripts/evaluate_gnn.py \
  --checkpoint local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/checkpoints/checkpoint_best.pt \
  --config configs/graphsage_train.yaml \
  --partition validation \
  --stream-cache-dir data/processed/d4_logon_cache \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --standardizer-path models/edge_standardizer.pt \
  --initial-graph-state local/runs/phase6_4_0_graphsage/graphsage_ep1_gate/train_end_tracker.pt \
  --output-dir experiments/graphsage_ep1_val
```

### Step 5: GATv2 Epoch 1 & Resumed Epoch 2 Training & Validation Evaluation
Uses `configs/gat_train.yaml` (`heads: 4`, `head_dim: 16`, `hidden_dim: 64`, `seed: 42`, `deterministic: true`):
```bash
# Epoch 1
.venv/bin/python scripts/train_gnn.py \
  --config configs/gat_train.yaml \
  --stream-cache-dir data/processed/d4_logon_cache \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --standardizer-path models/edge_standardizer.pt \
  --output-dir local/runs/phase6_4_1_gatv2 \
  --run-id gatv2_ep1_gate \
  --stop-after-epoch 1 \
  --save-train-end-state local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/train_end_tracker.pt

# Epoch 2 (resumed from Epoch 1 checkpoint_latest.pt)
.venv/bin/python scripts/train_gnn.py \
  --config configs/gat_train.yaml \
  --stream-cache-dir data/processed/d4_logon_cache \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --standardizer-path models/edge_standardizer.pt \
  --resume-checkpoint local/runs/phase6_4_1_gatv2/gatv2_ep1_gate/checkpoints/checkpoint_latest.pt \
  --output-dir local/runs/phase6_5_1_gatv2 \
  --run-id gatv2_ep2_gate \
  --stop-after-epoch 2 \
  --save-train-end-state local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/train_end_tracker.pt

# Independent Validation evaluation for Epoch 2
.venv/bin/python scripts/evaluate_gnn.py \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --config configs/gat_train.yaml \
  --partition validation \
  --stream-cache-dir data/processed/d4_logon_cache \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --standardizer-path models/edge_standardizer.pt \
  --initial-graph-state local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/train_end_tracker.pt \
  --output-dir experiments/gatv2_ep2_val
```

### Step 6: Phase 5.3 Classical Baselines (Training & Validation Only)
Uses default `logon_only=True` and `seed=42`. **Always pass `--partition validation`** explicitly to `scripts/evaluate.py` (its default is `both`, which would score Test):
```bash
.venv/bin/python scripts/train_baselines.py \
  --model all \
  --partition train \
  --auth-path data/raw/lanl/auth.txt.gz \
  --output-dir artifacts/phase5_3/models \
  --cache-dir artifacts/phase5_3/cache \
  --batch-size 10000 \
  --seed 42 \
  --n-jobs 1

.venv/bin/python scripts/evaluate.py \
  --model all \
  --partition validation \
  --auth-path data/raw/lanl/auth.txt.gz \
  --redteam-path data/raw/lanl/redteam.txt.gz \
  --models-dir artifacts/phase5_3/models \
  --output-dir artifacts/phase5_3/analysis \
  --cache-dir artifacts/phase5_3/cache \
  --batch-size 10000 \
  --seed 42
```

---

## Historical D4 Validation Reference Results & Methodological Caveats

These metrics are **historical reference results** recorded during Phase 5.3, Phase 6.4, and Phase 6.5 on the D4 Validation `LogOn` split (`t in [691200, 1036800)`, `27,936,638` candidates, `266` matched Red Team positives):

| Model / Checkpoint | R@50 | R@100 | R@500 | R@1000 | MRR | Reference Runtime Notes (RTX 3050 4 GB) |
|---|---:|---:|---:|---:|---:|---|
| `FirstSeenEdge` (`R3`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000147` | Phase 5.3 baseline |
| `IsolationForest` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000000` | Phase 5.3 baseline (`100` trees, `seed=42`) |
| `OneClassSVM` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000014` | Phase 5.3 (`20,000`-row uniform-stride train subsample) |
| `HeteroGraphSAGE` (Epoch 1) | `0.0000` | `0.0113` | `0.1090` | `0.1654` | `0.000415` | `45,941.77s` (~12.8h), peak RAM `3,273.48 MiB` |
| `HeteroGAT` / `GATv2` (Epoch 1) | `0.0038` | `0.0113` | `0.1053` | **`0.2256`** | `0.000582` | `64,371.79s` (~17.9h), peak RAM `3,297.29 MiB` |
| `HeteroGAT` / `GATv2` (Epoch 2) | **`0.0075`** | **`0.0188`** | **`0.1353`** | `0.1729` | **`0.000725`** | `64,800.37s` (~18.0h), peak RAM `3,293.70 MiB` |

### Interpretation Caveats
- **Validation labels used for model selection:** Checkpoints were compared using Validation Red Team labels (`recall_at_100`).
- **Training paused / Test untouched:** GNN training is paused after GATv2 Epoch 2; D4 Test (`[1036800, 1296000)`) remains un-evaluated.
- **No negative ground truth:** Unmatched authentication rows are unknown/unverified events, not confirmed benign negatives.
- **Cross-hardware floating-point tolerance:** `torch.use_deterministic_algorithms(True, warn_only=True)` leaves sparse/scatter CUDA kernels sensitive to minor driver or GPU architecture differences across machines.
