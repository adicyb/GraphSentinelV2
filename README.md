# GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks

GraphSentinel is a reproducible, strictly chronological framework for investigating enterprise authentication lateral movement using the Los Alamos National Laboratory (LANL) telemetry dataset. It implements classical tabular/heuristic baselines alongside a temporal heterogeneous Graph Neural Network (A10 `USER`/`HOST` architecture with `HeteroGraphSAGE` and `HeteroGAT` / `GATv2Conv`), an offline causal inference engine, a seven-command analyst CLI, conservative explainability and correlative attack-chain tooling, and a read-only local SOC dashboard.

**Research Question:**
> *Can temporal heterogeneous graph learning improve the identification and ranking of suspicious authentication activity in enterprise networks, while supporting the reconstruction and analysis of potential lateral-movement attack chains?*

**Core Contributions:**
1. **Causal temporal heterogeneous graph learning** using `GraphSAGE` (`HeteroGraphSAGE`) and `GATv2` (`HeteroGAT`).
2. **Event-level anomaly ranking** using graph-based detection and behavioural baselines (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM`).
3. **Temporal attack-chain reconstruction and analyst-facing explanations**, with clearly stated evaluation limitations.

> [!IMPORTANT]
> **Implemented Research Scope & Limitations**
> - **Authentication-only evaluated models:** Evaluated baselines and GNN models score `auth` telemetry only (`LogOn` rows for GNN; all `auth` orientations cleanly scoped for baselines). **Network-flow (`flows`), process (`proc`), and DNS (`dns`) telemetry are not fused into any evaluated model; multimodal fusion is deferred and not implemented.**
> - **Training & evaluation state:** GNN training is currently **paused after GATv2 Epoch 2**. Checkpoints were selected using **Validation Red Team labels (`266` matched positives)** via `recall_at_100`. **No GNN D4 Test-partition (`[1036800, 1296000)`) evaluation has been performed.**
> - **Modest validation recall, chain status & label semantics:** Absolute GNN validation recall remains modest (see [Verified Validation Results](#verified-validation-results-d4-val-only)). Unmatched authentication events are **unknown / unverified**, never assumed benign negatives. Reconstructed attack chains are **`correlative_candidate_only`** (never confirmed lateral movement), and **no experimentally validated multi-hop attack-chain detection accuracy, early-detection latency, PR-AUC, ROC-AUC, true FPR, or zero-day detection claims are made.**

---

## Implemented Architecture & Capabilities

1. **Streaming Ingestion & Canonical Schemas (`ingestion/`, `schema/`):**
   - Chunked `.txt.gz` parsers for `auth`, `flows`, `proc`, and `dns` with schema auditing (`scripts/validate_data.py`). Downstream feature/graph pipelines consume `auth` telemetry only; `flows`/`proc`/`dns` end after ingestion validation.
   - `AuthEvent` canonical schema with dataset-relative integer seconds and string-preserved network ports.
2. **D4 Chronological Split & Training-Only Standardization (`features/`, `training/`):**
   - Frozen Decision **D4** half-open partitions over Days 0–14 (`t in [0, 1296000)` s): Train `[0, 691200)` (`50` matched `LogOn` positives), Validation `[691200, 1036800)` (`266` matched `LogOn` positives), Test `[1036800, 1296000)` (`307` matched `LogOn` positives, quarantined/unevaluated for GNNs).
   - 35-feature `StreamingBehavioralExtractor` for tabular baselines; Train-fitted `EdgeFeatureStandardizer` (`models/edge_standardizer.pt`) and binary D4 `LogOn` event cache (`build_d4_event_shards`).
3. **A10 Temporal Heterogeneous Graph & Models (`graph/`, `models/`):**
   - `USER` and `HOST` node types with typed directed relations `R1` (`USER -> dst HOST`, `logon_to`), `R2` (`USER -> src HOST`, `originates_at`), `R3` (`src HOST -> dst HOST`, `communicates_with`), and explicit reverse channels (`R1_rev`, `R2_rev`, `R3_rev`).
   - Custom deterministic causal CSR `HeteroNeighborSampler` (`fanout=[15, 10]`, strict pre-update `last_seen < t`, recursive midpoint subbatch splitting at `90,000` edges — no `pyg-lib` or `torch-sparse` required).
   - `HeteroGraphSAGE` (`EdgeConditionedSAGEConv`) and `HeteroGAT` (`GATv2Conv`, 4 heads) encoders paired with a 192D tripartite MLP `TripartiteEventScoringHead` trained via `MarginRankingLoss(margin=1.0)` against sampled-unobserved negatives.
   - Classical baselines: `FirstSeenEdge` (on `R3`), `IsolationForest`, and `OneClassSVM` (`20,000`-row training subsample).
4. **Phase 7.1–7.4 Inference, CLI, Explainability & Read-Only Dashboard:**
   - **Inference (`detection/inference.py`):** `CheckpointPredictor` (checkpoint schemas `v1.0–v1.4`) and `TemporalInferenceEngine` with score-before-update timestamp atomicity, deterministic daily `TopKAlertBuffer`, and strict `[1036800, 1296000)` Test-partition blocking.
   - **CLI (`cli.py` / `graphsentinel`):** Seven subcommands: `validate`, `score`, `replay`, `alerts`, `status`, `explain`, and `dashboard`.
   - **Explainability & Attack Chains (`explainability/`, `attack_chain/`):** Read-only `CausalSubgraphExtractor`, `GATAttentionExtractor` (`score_invariance_verified` checked separately from `recomputed_score_parity_status="not_verified"`), explicit replay states (`coverage_verified` / `coverage_assumed` / `coverage_incomplete`), conservative low-confidence ATT&CK candidates (`T1078`, `T1021`), and deterministic `correlative_candidate_only` (`is_confirmed_lateral_movement=false`, unvalidated multi-hop accuracy) chains.
   - **Analyst Dashboard (`dashboard/`):** Localhost (`127.0.0.1`) HTTP UI with Jinja2 autoescaping, `GET`/`HEAD`-only routes, CSP `script-src 'none'`, Test-partition guards, and persistent **`SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS`** banner when displaying synthetic demo bundles.

---

## Verified Validation Results (D4 Val Only)

All metrics below were measured on the **D4 Validation `LogOn` split (`t in [691200, 1036800)`, `27,936,638` candidates, `266` matched Red Team positives)**. D4 Test remains **unevaluated**.

| Model / Epoch | R@50 | R@100 | R@500 | R@1000 | MRR | Notes |
|---|---:|---:|---:|---:|---:|---|
| `FirstSeenEdge` (`R3`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000147 | Phase 5.3 validation baseline (`0/266` in top-1000/day) |
| `IsolationForest` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000000 | `< 5e-7` MRR; Phase 5.3 validation baseline |
| `OneClassSVM` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000014 | Fitted on 20,000 train subsample (`0.0355%`) |
| `HeteroGraphSAGE` (Epoch 1) | 0.0000 | 0.0113 | 0.1090 | 0.1654 | 0.000415 | Phase 6.4 validation; `3/266` at R@100 |
| `HeteroGAT` / `GATv2` (Epoch 1) | 0.0038 | 0.0113 | 0.1053 | **0.2256** | 0.000582 | Phase 6.4 validation; `60/266` at R@1000 |
| `HeteroGAT` / `GATv2` (Epoch 2) | **0.0075** | **0.0188** | **0.1353** | 0.1729 | **0.000725** | Phase 6.5 validation (`5/266` at R@100); training paused |

*(Note: Daily per-day budget saturation limits Day-8 oracle `R@50` to `20.68%` and `R@100` to `39.47%` due to 261 positives occurring on Day 8.)*

---

## Installation & Quickstart

### 1. Environment Installation (`uv`, Recommended)
Declare portable runtime dependencies in [pyproject.toml](pyproject.toml) and [requirements.txt](requirements.txt) without binding to a specific CUDA driver:

```bash
# Create an isolated Python 3.12 virtual environment and install GraphSentinel (editable) + dev tools (`pytest`, `ruff`):
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

*(With an already-activated `.venv`, run `uv pip install -e ".[dev]"`. For runtime-only dependencies without dev tools, run `uv pip install --python .venv/bin/python -r requirements.txt` or `uv pip install --python .venv/bin/python -e .`. If installing GraphSentinel into an environment where you intentionally already installed a host-specific PyTorch/CUDA build and want to preserve it unchanged: `uv pip install --python .venv/bin/python --no-deps -e .`.)*

> **Archived Research Environment Snapshot ([requirements-lock.txt](requirements-lock.txt)):** The exact Linux + CUDA 13.2 environment used in historical workstation experiments (`Python 3.12.16`, `torch==2.15.0+cu132`, `torch-geometric==2.8.1`, NVIDIA CUDA 13.2 packages) is preserved in `requirements-lock.txt` as a pinned research snapshot rather than the default portable install path.

### 2. Artifact Restoration on a Clean Git Clone
Trained checkpoints, `models/edge_standardizer.pt`, and raw LANL files are gitignored and not bundled in Git. Before running inference, checkpoint validation, or the synthetic demo on a clean clone, either restore the portable non-dataset artifact bundle ([docs/Reproducibility_Runbook.md](docs/Reproducibility_Runbook.md)) or run full D4 training:

```bash
# Verify bundle safety, sizes, and SHA-256 digests, then extract atomically into repo root:
.venv/bin/python scripts/artifact_bundle.py --format text verify --archive /path/to/graphsentinel-d4-artifacts-v1.tar.gz
.venv/bin/python scripts/artifact_bundle.py --format text extract --archive /path/to/graphsentinel-d4-artifacts-v1.tar.gz --dest .
```

*(Integrity verification checks SHA-256 digests and sizes against the bundle manifest; it does not independently prove training provenance.)*

### 3. CLI Usage, Flag Placement & Operational Examples
Global `--format {text,json}` is a **top-level argument placed before the subcommand**:

```bash
# CLI & module help
.venv/bin/graphsentinel --help
.venv/bin/python -m graphsentinel --help

# Validate production checkpoints against the frozen D4 edge standardizer
.venv/bin/graphsentinel --format json validate \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt --device cpu

# Inspect checkpoint & standardizer provenance
.venv/bin/graphsentinel --format json status \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt

# Score or replay pre-Test telemetry (or verified --stream-cache-dir --split val; --output-k 100 writes alerts_top100.jsonl instead of the default alerts_top1000.jsonl)
.venv/bin/graphsentinel --format json score \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt \
  --input <pretest_auth.txt.gz> --max-events 1000 --output-k 100 --output-dir local/runs/op_score

.venv/bin/graphsentinel replay \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt \
  --input <pretest_auth.txt.gz> --output-dir local/runs/op_replay \
  --save-end-graph-state local/runs/op_replay/end_state.pt

# Inspect, filter, and explain exported alerts (non-Test only)
.venv/bin/graphsentinel alerts --input local/runs/op_score/alerts_top100.jsonl --k 100 --limit-display 10
.venv/bin/graphsentinel explain \
  --alerts-jsonl local/runs/op_score/alerts_top100.jsonl \
  --input <pretest_auth.txt.gz> \
  --checkpoint local/runs/phase6_5_1_gatv2/gatv2_ep2_gate/checkpoints/checkpoint_best.pt \
  --standardizer-path models/edge_standardizer.pt \
  --output-json local/runs/op_score/explanations.json

# Verify dashboard read-only configuration or launch localhost console
.venv/bin/graphsentinel --format json dashboard --check-only --run-dir local/runs/op_score
.venv/bin/graphsentinel dashboard --run-dir local/runs/op_score
```

### 4. Run the Synthetic Analyst Dashboard Demo
Generates constructed `SYNTH_*` pre-Test telemetry (never reads Red Team labels or computes Recall@K/MRR; requires an existing trained checkpoint):

```bash
.venv/bin/python scripts/run_synthetic_dashboard_demo.py --output-dir local/demo/synthetic_preview
.venv/bin/graphsentinel --format json dashboard --check-only --run-dir local/demo/synthetic_preview
.venv/bin/graphsentinel dashboard --run-dir local/demo/synthetic_preview
```

### 5. Verification & Experiment Reproduction
```bash
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -rs -q
```
*(One test in `tests/test_environment_smoke.py` skips intentionally when optional `pyg-lib`/`torch-sparse` packages are absent, as GraphSentinel uses its custom `HeteroNeighborSampler`. For full D4 Validation reproduction commands from raw LANL data, see [docs/Reproducibility_Runbook.md](docs/Reproducibility_Runbook.md).)*

---

## Repository Layout & Known Stubs

```text
GRAPHSENTINALv2/
├── configs/
│   ├── data.yaml                   # Frozen D4 partition timestamps
│   ├── graphsage_train.yaml        # Authoritative GraphSAGE A10/D4 config
│   ├── gat_train.yaml              # Authoritative GATv2 A10/D4 config
│   └── {default,features,models}.yaml  # DEPRECATED Phase 0/1 drafts
├── src/graphsentinel/
│   ├── __main__.py, cli.py         # 7-command CLI (`validate`, `score`, `replay`, `alerts`, `status`, `explain`, `dashboard`)
│   ├── ingestion/, schema/         # Chunked LANL readers (`auth` active; `flows`/`proc`/`dns` validation-only; `lanl/redteam.py` stub)
│   ├── features/, graph/, models/  # Behavioral 35D baselines + A10 GraphSAGE/GATv2 + edge standardizer
│   ├── training/, evaluation/      # Training config/seeding, D4 shard cache, `StreamingPartitionEvaluator` & `read_redteam`
│   ├── detection/, explainability/ # `TemporalInferenceEngine`, causal subgraphs, GAT attention, conservative ATT&CK
│   ├── attack_chain/, dashboard/   # Candidate-only temporal correlator & read-only localhost web UI
│   ├── utils/                      # Chronological D4 split guards and guarded software provenance
│   └── fusion/__init__.py          # STUB — multimodal late fusion deferred
├── scripts/
│   ├── artifact_bundle.py, build_d4_shards.py, validate_data.py, fit_edge_standardizer.py
│   ├── train_baselines.py, evaluate.py, train_gnn.py, evaluate_gnn.py, smoke_train_{gat,graphsage}.py
│   ├── run_synthetic_dashboard_demo.py, inspect_redteam.py, join_redteam_auth.py, analyze_candidates.py
│   ├── build_features.py, graphsentinel_b9_diagnostics_proposal.py
│   └── build_graphs.py, replay.py  # STUBS (`NotImplementedError`; superseded by `stream_cache.py` & `graphsentinel replay`)
├── docs/                           # Specifications, decision log, protocol, reproducibility runbook, diagrams
├── tests/                          # Automated synthetic & bounded-smoke regression suite
├── pyproject.toml                  # Package metadata, dependencies, CLI script, package-data
├── requirements.txt                # Portable runtime requirements
└── requirements-lock.txt           # Exact Linux + CUDA 13.2 experiment snapshot
```

---

## Data Policy & Documentation

- **Raw data quarantine:** LANL datasets (`data/raw/lanl/`) and derived caches (`data/processed/`) are gitignored and never committed.
- **Documentation index:** See [docs/README.md](docs/README.md), [docs/Reproducibility_Runbook.md](docs/Reproducibility_Runbook.md), [docs/Evaluation_Protocol.md](docs/Evaluation_Protocol.md), [docs/Decision_Log.md](docs/Decision_Log.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE_NOTES.md](LICENSE_NOTES.md).
