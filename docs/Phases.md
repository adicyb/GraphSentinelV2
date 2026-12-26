# Implementation Phases and Gating Protocol

**Project Title**: GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks  
**Status**: Historical Phase 0–10 Roadmap + Realized Execution Mapping (Final Scope Aligned)  
**Purpose**: Preserve the initial eleven-phase technical roadmap alongside a verified mapping to realized project execution through Phase 7.4 (plus packaging/reproducibility closure) and deferred future extensions.

> [!IMPORTANT]
> **Realized Execution Summary & Core Contributions**
> - **Three Core Contributions:** (1) Causal temporal heterogeneous graph learning (`HeteroGraphSAGE`, `HeteroGAT` / `GATv2Conv` on A10 `USER`/`HOST` `LogOn` graphs); (2) Event-level anomaly ranking (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM`, and GNN models via `Recall@K` and `MRR`); (3) Temporal attack-chain reconstruction (`correlative_candidate_only`) and analyst-facing explanations (`cli.py`, `explainability/`, read-only `dashboard/`).
> - **Implemented:** Foundations & Ingestion (`Phases 0–2`), Protocol & Red Team inspection/D4 freeze (`Phase 3` via `evaluation/redteam_inspection.py`; `ingestion/lanl/redteam.py` left as unused stub), Authentication Baselines (`Phase 4–5.3`), A10 Temporal Heterogeneous Authentication (`LogOn`) `GraphSAGE` & `GATv2` training & Validation evaluation (`Phase 6.1–6.5`, paused after `GATv2 Epoch 2` with Validation `recall_at_100` selection and modest Validation recall), Causal Inference Engine (`Phase 7.1`), 7-Command `graphsentinel` CLI (`Phase 7.2`; supersedes stub `scripts/replay.py`), Causal Explainability & Candidate Attack Chains (`Phase 7.3`), Read-Only Local Analyst Dashboard + Synthetic Demo (`Phase 7.4`), and Packaging/Bundle/Runbook tooling (`Phase 9.2–9.5`).
> - **Deferred / Not Implemented:** Multimodal `flows`/`proc` fusion (`Original Planned Phases 6/8`; `fusion/__init__.py` stub) and GNN D4 Test evaluation (`[1036800, 1296000)` remains untouched).
> - **Dropped / Unvalidated:** PR-AUC, ROC-AUC, true FPR, and hop-index metrics (`Evaluation_Protocol.md` §7.1 / §8.1); early-detection latency and multi-hop attack-chain detection accuracy remain unvalidated; `mypy` replaced in `pyproject.toml` by `ruff` + `pytest`.

---

## Phase Overview and Engineering Principles

Development progressed from foundations and data validation into authentication baselines, A10 GNN training/validation, Phase 7.1–7.4 inference/analyst tooling, and Phase 9.2–9.6 packaging and documentation closure. The original Phase 0–10 design roadmap below is preserved for traceability with per-phase status annotations.

---

## Phase 0: Environment Audit & Toolchain Verification *(Completed)*
- **Goal**: Audit host compute, CUDA toolchain, memory constraints, and library compatibility to establish an unshakeable operational foundation.
- **Deliverables**:
  - Environment audit report documenting Python 3.12 version, PyTorch (`2.15.0+cu132`), CUDA toolkit level, and PyG (`2.8.1`) compatibility.
  - Portable `requirements.txt` + `pyproject.toml` dependencies and CUDA 13.2 host snapshot `requirements-lock.txt`.
- **Entry Gate**: Clean workspace; initial repository skeleton and documentation set established.
- **Exit Gate**: Successful execution of minimal PyTorch CUDA tensor allocation (`tests/test_environment_smoke.py`; PyG C++ `NeighborLoader` skipped intentionally in favor of custom causal CSR `HeteroNeighborSampler`).

---

## Phase 1: Foundation & Canonical Schemas *(Completed)*
- **Goal**: Implement canonical event models, entity representations, and base parser interfaces under strict lint and unit testing.
- **Deliverables**:
  - Complete `schema/entities.py`, `schema/events.py`, and `schema/enums.py`.
  - Abstract base classes in `ingestion/base.py`.
  - Unit tests validating schema serialization and string port preservation.
- **Entry Gate**: Phase 0 Exit Gate passed.
- **Exit Gate**: All schema unit tests passing; zero lint errors under Ruff (type annotations audited via code review and Ruff rather than `mypy`).

---

## Phase 2: Telemetry Ingestion & Stream Validation *(Completed)*
- **Goal**: Implement streaming, chunked parsers for LANL raw telemetry streams (`auth`, `flows`, `proc`, `dns`) with integrity validation.
- **Deliverables**:
  - Implemented parsers in `ingestion/lanl/`.
  - Standalone data validation script in `scripts/validate_data.py`.
  - Validation audit report detailing field distributions, delimiter consistency, and timestamp monotonicity.
- **Entry Gate**: Phase 1 Exit Gate passed; sample/raw files validated cleanly.
- **Exit Gate**: Validation script parses streams without exceptions; reports zero invalid timestamps or unexpected column counts.

---

## Phase 3: Red Team Ground Truth Inspection & Protocol Freeze *(Completed)*
- **Goal**: Inspect sparse Red Team compromise events, isolate ground truth strictly to the evaluation tier, and freeze chronological partition boundaries.
- **Deliverables**:
  - Analysis report on Red Team event distribution, compromised user accounts, and affected hosts.
  - Frozen chronological split boundaries (`D4`) stored in `configs/data.yaml`.
  - Isolated ground truth loader implemented in `evaluation/redteam_inspection.py` (`ingestion/lanl/redteam.py` remains an unused stub).
- **Entry Gate**: Phase 2 Exit Gate passed.
- **Exit Gate**: Chronological cutoffs mathematically verified to prevent future lookahead; ground truth isolated exclusively to `evaluation/`.

---

## Phase 4: Behavioral Profiling & Baseline Anomaly Models *(Completed on D4 Validation)*
- **Goal**: Extract tabular behavioral baseline features over temporal windows and train unsupervised anomaly models (FirstSeenEdge, Isolation Forest, One-Class SVM).
- **Deliverables**:
  - Behavioral feature extraction modules in `features/`.
  - Baseline model wrappers in `models/` and execution script in `scripts/train_baselines.py` + `scripts/evaluate.py`.
  - Serialized baseline models fitted exclusively on the training partition (`OneClassSVM` fitted on 20k train subsample) and evaluated on D4 Validation.
- **Entry Gate**: Phase 3 Exit Gate passed; training partition events generated.
- **Exit Gate**: Behavioral baselines compute deterministic anomaly scores over validation data; zero memory exhaustion during training.

---

## Phase 5: Dynamic Graph Representation & GraphSAGE / GAT Link Prediction *(Completed on D4 Validation; Paused After GATv2 Ep2)*
- **Goal**: Construct dynamic temporal interaction graphs (`A10` `USER`/`HOST`, `R1`/`R2`/`R3`) and train inductive `HeteroGraphSAGE` and `HeteroGAT` (`GATv2Conv`) models for relational event scoring.
- **Deliverables**:
  - Temporal graph engine and custom causal CSR `HeteroNeighborSampler` in `graph/`.
  - `HeteroGraphSAGE` and `HeteroGAT` implementations in `models/`.
  - Mini-batch link prediction training and streaming D4 Validation pipeline (`scripts/train_gnn.py`, `scripts/evaluate_gnn.py`).
- **Entry Gate**: Phase 4 Exit Gate passed; D4 binary `LogOn` event cache & `EdgeFeatureStandardizer` built.
- **Exit Gate**: Stable training on RTX 3050 (`4 GB` VRAM); D4 Validation ranking evaluated (`Recall@K`, `MRR`) up through GATv2 Epoch 2. GNN training is currently paused; D4 Test remains unevaluated.

---

## Phase 6 (Original Design): Multimodal Shared Window Alignment (Proc & Flows) *(Deferred)*
- **Original Goal**: Align process execution and network flow telemetry into a synchronized observation window alongside authentication graphs.
- **Current Status**: **Deferred.** `flows`, `proc`, and `dns` stop after ingestion validation; evaluated GNN and baseline models remain authentication-only.

---

## Phase 7 (Original Design): GAT & Multimodal Ablations *(GAT Realized on Auth; Multimodal Ablations Deferred)*
- **Original Goal**: Introduce attention-based relational modeling (`HeteroGAT`) and single-/multi-modality benchmark runs.
- **Current Status**: `HeteroGAT` (`GATv2Conv`) implemented and evaluated on D4 `auth` (`LogOn`) Validation (Phases 6.4/6.5 in execution logs). `flows`-only and `proc`-only model ablations remain **deferred**.

---

## Phase 8 (Original Design): Multimodal Evidence Fusion & Attack-Chain Correlation *(Fusion Deferred; Candidate Chains Implemented)*
- **Original Goal**: Implement masked late fusion in `fusion/` and correlate alerts into chains.
- **Current Status**: `src/graphsentinel/fusion/__init__.py` remains an unimplemented stub (**deferred**). Conservative temporal correlation (`correlative_candidate_only`, `is_confirmed_lateral_movement=false`) is implemented in `src/graphsentinel/attack_chain/` (Phase 7.3).

---

## Phase 9 (Original Design): Early-Detection Metrics & Error Analysis *(Superseded by D2/D4 Validation Protocol)*
- **Original Goal**: Evaluate hop-index/latency, PR-AUC, and test-split false positives.
- **Current Status**: Hop-index dropped and PR-AUC / true FPR **prohibited** (`Evaluation_Protocol.md`). Latency remains unmeasured; Test evaluation has not been performed. Unmatched alerts are reported strictly as unmatched alert counts rather than verified false positives.

---

## Phase 10 (Realized as Phases 7.1–7.4): Inference, CLI Replay, Explainability & Analyst Dashboard *(Completed)*
- **Goal**: Deliver causal offline inference, analyst CLI commands, honest explainability, and read-only visualization.
- **Delivered Artifacts**:
  - Phase 7.1 causal inference engine (`src/graphsentinel/detection/inference.py`).
  - Phase 7.2 7-command `graphsentinel` CLI (`src/graphsentinel/cli.py`, superseding `scripts/replay.py` stub).
  - Phase 7.3 causal subgraph, GAT attention invariance check, conservative T1078/T1021 candidates, and candidate chains (`src/graphsentinel/explainability/`, `src/graphsentinel/attack_chain/`).
  - Phase 7.4 read-only localhost analyst dashboard (`src/graphsentinel/dashboard/`) + `scripts/run_synthetic_dashboard_demo.py`.
- **Verification**: Verified via `pytest -rs -q` and `ruff check src tests` with strict D4 Test blocking.
