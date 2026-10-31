# Implementation Phases and Gating Protocol

**Status**: DRAFT v0.1  
**Purpose**: Define the phased technical execution plan from Phase 0 to Phase 10, detailing goals, deliverables, entry criteria, and exit verification gates for each stage without calendar date commitments.

---

## Phase Overview and Engineering Principles

Development progresses sequentially through eleven gated phases. Transition to a subsequent phase requires formal satisfaction of all exit gate criteria for the preceding phase. Milestones reflect verifiable technical artifacts, not speculative timelines.

---

## Phase 0: Environment Audit & Toolchain Verification
- **Goal**: Audit host compute, CUDA toolchain, memory constraints, and library compatibility to establish an unshakeable operational foundation.
- **Deliverables**:
  - Environment audit report documenting Python version, PyTorch release, CUDA toolkit level, and PyG driver compatibility.
  - Pinned `requirements.txt` reflecting verified versions compatible with host hardware (Intel i5-12500H, ~14 GB RAM, NVIDIA RTX 3050 4 GB VRAM).
- **Entry Gate**: Clean workspace; initial repository skeleton and documentation set established.
- **Exit Gate**: Successful execution of a minimal PyTorch CUDA tensor allocation and PyG mini-batch neighbor sampling benchmark without OOM.

---

## Phase 1: Foundation & Canonical Schemas
- **Goal**: Implement canonical event models, entity representations, and base parser interfaces under strict type checking.
- **Deliverables**:
  - Complete `schema/entities.py`, `schema/events.py`, and `schema/enums.py`.
  - Abstract base classes in `ingestion/base.py`.
  - Unit tests validating schema serialization and string port preservation.
- **Entry Gate**: Phase 0 Exit Gate passed; pinned development environment active.
- **Exit Gate**: All schema unit tests passing; zero lint errors under Ruff; strict type conformance under mypy.

---

## Phase 2: Telemetry Ingestion & Stream Validation
- **Goal**: Implement streaming, chunked parsers for LANL raw telemetry streams (`auth`, `flows`, `proc`, `redteam`) with integrity validation.
- **Deliverables**:
  - Implemented parsers in `ingestion/lanl/`.
  - Standalone data validation script in `scripts/validate_data.py`.
  - Validation audit report detailing field distributions, delimiter consistency, and timestamp monotonicity.
- **Entry Gate**: Phase 1 Exit Gate passed; sample raw files placed in `data/samples/`.
- **Exit Gate**: Validation script parses sample streams without exceptions; reports zero invalid timestamps or unexpected column counts.

---

## Phase 3: Red Team Ground Truth Inspection & Protocol Freeze
- **Goal**: Inspect sparse Red Team compromise events, isolate ground truth strictly to the evaluation tier, and freeze chronological partition boundaries.
- **Deliverables**:
  - Analysis report on Red Team event distribution, compromised user accounts, and affected hosts.
  - Frozen chronological split boundaries (train/validation/test timestamps) stored in `configs/data.yaml`.
  - Isolated ground truth loader in `ingestion/lanl/redteam.py`.
- **Entry Gate**: Phase 2 Exit Gate passed; full or sample `redteam.txt.gz` parsed.
- **Exit Gate**: Chronological cutoffs mathematically verified to prevent future lookahead; ground truth isolated exclusively to `evaluation/`.

---

## Phase 4: Behavioral Profiling & Baseline Anomaly Models
- **Goal**: Extract tabular behavioral baseline features over temporal windows and train unsupervised anomaly models (Isolation Forest, One-Class SVM).
- **Deliverables**:
  - Behavioral feature extraction modules in `features/`.
  - Baseline model wrappers in `models/` and execution stub in `scripts/train_baselines.py`.
  - Serialized baseline models fitted exclusively on the training partition.
- **Entry Gate**: Phase 3 Exit Gate passed; training partition events generated.
- **Exit Gate**: Behavioral baselines compute deterministic anomaly scores over validation data; zero memory exhaustion during training.

---

## Phase 5: Dynamic Graph Representation & GraphSAGE Link Prediction
- **Goal**: Construct dynamic temporal interaction graphs and implement mini-batch GraphSAGE link prediction for relational anomaly scoring.
- **Deliverables**:
  - Graph construction module in `graph/` converting events to `torch_geometric.data.HeteroData`.
  - Inductive GraphSAGE model implementation in `models/`.
  - Mini-batch link prediction training pipeline in `scripts/train_gnn.py`.
- **Entry Gate**: Phase 4 Exit Gate passed; training graph snapshots constructed.
- **Exit Gate**: GraphSAGE trains stably on RTX 3050 (4 GB VRAM) using mini-batch neighbor sampling; loss converges monotonically on training batches.

---

## Phase 6: Multimodal Shared Window Alignment (Proc & Flows)
- **Goal**: Align process execution and network flow telemetry into a synchronized observation window alongside authentication graphs.
- **Deliverables**:
  - Multimodal window aligner linking host process spawns and outbound network connections to authentication events.
  - Extended heterogeneous graph schema incorporating `PROCESS` and `SERVICE` entities.
- **Entry Gate**: Phase 5 Exit Gate passed; `flows` and `proc` parsers operational.
- **Exit Gate**: Successfully construct joint multimodal graph snapshots across a test time slice without memory overflow.

---

## Phase 7: Graph Attention Networks (GAT), OC-SVM & Single-Modality Ablations
- **Goal**: Introduce attention-based relational modeling (GAT), evaluate One-Class SVM baselines, and execute single-modality benchmark runs.
- **Deliverables**:
  - Heterogeneous GAT model implementation in `models/`.
  - Complete single-modality baseline benchmark results across auth-only, flows-only, and proc-only configurations.
- **Entry Gate**: Phase 6 Exit Gate passed; multimodal aligned features available.
- **Exit Gate**: Fully logged comparative performance metrics across standalone baseline and GNN models over the validation split.

---

## Phase 8: Multimodal Evidence Fusion & Temporal Attack-Chain Correlation
- **Goal**: Implement late-fusion scoring with missing-modality indicator masking and correlate anomalous events into multi-hop attack chains.
- **Deliverables**:
  - Evidence fusion module in `fusion/` implementing $S_{hybrid} = f(S_{behavior}, S_{graph}, S_{temporal})$.
  - Validation-split score calibrator and threshold optimizer in `detection/`.
  - Temporal attack-chain correlator in `attack_chain/`.
- **Entry Gate**: Phase 7 Exit Gate passed; calibrated modality score outputs available.
- **Exit Gate**: Fusion engine handles simulated missing modalities without failure; multi-hop correlation successfully links consecutive test anomalies.

---

## Phase 9: Early-Detection Metrics & Error Analysis
- **Goal**: Execute early-detection evaluation (evaluating the hop-index feasibility gate and detection latency fallback) and conduct systematic error analysis.
- **Deliverables**:
  - Early-detection metric calculator in `evaluation/`.
  - Feasibility report determining whether Red Team annotations support multi-hop path reconstruction.
  - Comprehensive error analysis categorizing false positives into administrative bursts, automated batch jobs, and benign scans.
- **Entry Gate**: Phase 8 Exit Gate passed; attack chains reconstructed on test split.
- **Exit Gate**: Fully computed PR-AUC, detection latency, and false positive categorization logged for the complete test partition.

---

## Phase 10: CLI Replay, Analyst Dashboard & Final Research Report
- **Goal**: Deliver the interactive analyst replay harness, lightweight dashboard interface, and final research report documenting hypothesis tests.
- **Deliverables**:
  - Working CLI replay utility in `scripts/replay.py`.
  - Lightweight analyst dashboard in `src/graphsentinel/dashboard/`.
  - Comprehensive experimental report detailing results for research hypotheses H1 through H4.
- **Entry Gate**: Phase 9 Exit Gate passed; all evaluation metrics and test run artifacts serialized.
- **Exit Gate**: End-to-end replay verified via CLI demonstration; complete documentation package ready for review.
