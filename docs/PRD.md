# Product Requirements Document (PRD)

**Project Title**: GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks  
**Status**: Historical Phase 0–1 Product Vision (Annotated for Final Authentication-Only Scope Alignment)  
**Purpose**: Preserve the initial product vision, user personas, functional requirements (FR-01 through FR-15), and non-functional constraints, annotated to reflect the implemented authentication-only system and deferred scope.

> [!IMPORTANT]
> **Implemented vs. Deferred Scope Notice**
> - **Research Question:** *Can temporal heterogeneous graph learning improve the identification and ranking of suspicious authentication activity in enterprise networks, while supporting the reconstruction and analysis of potential lateral-movement attack chains?*
> - **Three Core Contributions:** (1) Causal temporal heterogeneous graph learning (`GraphSAGE`, `GATv2`); (2) Event-level anomaly ranking via graph-based detection and behavioural baselines; (3) Temporal attack-chain reconstruction (`correlative_candidate_only`) and analyst-facing explanations with explicit evaluation limitations.
> - **Implemented:** LANL ingestion/validation (`auth`, `flows`, `proc`, `dns`), D4 chronological splits, 35D authentication behavioral baselines (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM`), A10 temporal heterogeneous authentication (`LogOn`) graph and inductive `HeteroGraphSAGE` / `HeteroGAT` (`GATv2Conv`) models, Phase 7.1–7.4 offline inference engine, 7-command `graphsentinel` CLI, causal explainability, `correlative_candidate_only` chains, and read-only local SOC dashboard.
> - **Deferred / Not Implemented:** Multimodal `flows`/`proc` modeling and late fusion (`FR-09`, `FR-14` cross-modality), `PROCESS`/`SERVICE` graph nodes (`FR-06`).
> - **Methodologically Dropped / Limitations (`Evaluation_Protocol.md`):** PR-AUC, ROC-AUC, true FPR (`FR-12`), and hop-index claims (`FR-13`) are superseded by `Recall@K` (`K in {50, 100, 500, 1000}`) and `MRR`. No GNN D4 Test evaluation (`[1036800, 1296000)`), no early-detection latency benchmark, and no experimentally validated multi-hop attack-chain detection accuracy exist; Validation recall remains modest and GNN training is paused after GATv2 Epoch 2.

---

## 1. Product Vision *(Historical Framing + Realized Scope)*
GraphSentinel was originally scoped as a multimodal, temporal graph-learning framework for detecting enterprise lateral movement. In the delivered research implementation, evaluated detection models operate strictly on **authentication (`auth`) telemetry** under frozen Decision A10/D4 invariants, while `flows`/`proc` multimodal fusion remains deferred for future extension.

---

## 2. Target Users and Personas

### 2.1 Security Operations Center (SOC) Analyst
- **Role**: Tier-2/Tier-3 security analyst investigating alerts and conducting proactive threat hunting.
- **Pain Points**: Overwhelmed by alert fatigue from isolated host-level alarms; lacks multi-hop relational context; struggles to connect disparate authentication events into a coherent intrusion timeline.
- **Needs**: High-precision prioritization of lateral movement activity; correlated attack chains; clear subgraph evidence and explanations for why an interaction is anomalous.

### 2.2 Cybersecurity Machine Learning Researcher
- **Role**: Applied ML/AI researcher studying graph representation learning and intrusion detection.
- **Pain Points**: Pervasive temporal and label leakage in published academic literature; lack of open benchmarks reflecting extreme enterprise class imbalance; difficulty reproducing complex GNN baselines.
- **Needs**: Strictly chronological evaluation splits; isolated ground truth; transparent modular code architecture; reproducible modality ablation benchmarks.

---

## 3. Problem Statement
Adversaries who gain an initial foothold in an enterprise network rarely deploy obvious malware on every system. Instead, they leverage lateral movement—utilizing compromised legitimate credentials, native remote execution tools (e.g., PsExec, WMI, PowerShell), and remote desktop protocols to transition from workstation to workstation in search of high-value assets.

Because these authentication events and administrative sessions share identical protocols and mechanisms with benign operations, traditional thresholding and single-point behavioral detectors fail to discriminate between benign administration and adversary traversal without generating intolerable false-positive rates. Effectively isolating these subtle relational signals requires modeling the enterprise network as an evolving, heterogeneous interaction graph.

---

## 4. Functional Requirements

- **FR-01: Multimodal Telemetry Ingestion**: The system shall stream and parse heterogeneous enterprise telemetry sources, specifically authentication events (`auth`), network flow records (`flows`), process executions (`proc`), and sparse evaluation labels (`redteam`).
- **FR-02: Data Validation and Schema Auditing**: The system shall perform automated schema compliance checks, enforce monotonic dataset-relative timestamp ordering, and generate pre-processing validation reports.
- **FR-03: Canonical Event Normalization**: The system shall map diverse input streams into a unified `SecurityEvent` data model, preserving ports as strings and recording dataset-relative timestamps without Unix epoch assumptions.
- **FR-04: Chronological Data Partitioning**: The system shall enforce non-overlapping, strictly chronological partitioning into Train, Validation, and Test sets to prevent temporal data leakage.
- **FR-05: Tabular Behavioral Feature Engineering**: The system shall compute historical behavioral profiles for users and hosts over configurable time windows, tracking logon frequency, failure ratios, and novel destination occurrences.
- **FR-06: Heterogeneous Temporal Graph Construction**: Implemented for A10 `USER` and `HOST` nodes (`R1`, `R2`, `R3` and reverses) over `LogOn` authentication events; `PROCESS` and `SERVICE` graph nodes are **deferred**.
- **FR-07: Behavioral Baseline Modeling**: **Implemented** (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM` fitted on Training split).
- **FR-08: Relational Graph Neural Network Modeling**: **Implemented** (`HeteroGraphSAGE` and `HeteroGAT` / `GATv2Conv` with 192D tripartite event-scoring head on `LogOn` events; training currently paused after GATv2 Epoch 2).
- **FR-09: Multimodal Evidence Late Fusion**: **Deferred** (`src/graphsentinel/fusion/__init__.py` remains a stub).
- **FR-10: Operating-Point Selection**: **Implemented via predefined daily alert budgets** (`K in {50, 100, 500, 1000}`); supervised threshold/probability calibration is unsupported without verified benign negatives (`Evaluation_Protocol.md` §7.3).
- **FR-11: Correlative Attack-Chain Reconstruction**: **Implemented as conservative candidate correlation** (`correlative_candidate_only`, `is_confirmed_lateral_movement=false` in `attack_chain/`).
- **FR-12: Leak-Free Evaluation Engine**: **Implemented via known-positive ranking metrics** (`Recall@K`, `MRR`, and unmatched alert counts on Validation); PR-AUC, ROC-AUC, and true FPR are **mathematically prohibited** without verified benign labels. D4 Test has not been evaluated.
- **FR-13: Early-Detection Metric Evaluation**: Hop index was **dropped** under Decision D2 (`Evaluation_Protocol.md` §8.1); episode latency / fan-out breadth evaluation across models was **not executed** in current auth-only benchmarks.
- **FR-14: Systematic Modality Ablation**: **Deferred** (`auth`-only experiments completed; `flows`/`proc` ablations unimplemented).
- **FR-15: Analyst Interface and Replay**: **Implemented** via `graphsentinel` 7-command CLI (`replay`, `explain`, `dashboard`, etc.) and read-only local SOC dashboard.

---

## 5. Non-Functional Requirements

- **NFR-01: Scientific Reproducibility**: All experiments, splits, and training pipelines must be fully deterministic with fixed random seeds, versioned configurations, and tracked artifact outputs.
- **NFR-02: Strict Leakage Prevention**: Ground truth annotations must remain isolated strictly to the evaluation tier; scalers and encoders must be fit exclusively on training data.
- **NFR-03: Resource Bounds & Memory Safety**: The offline prototype must operate within strict commodity hardware limits:
  - **CPU**: Intel Core i5-12500H
  - **Host Memory**: Approximately 14 GB RAM
  - **GPU**: NVIDIA GeForce RTX 3050 (4 GB VRAM)
  All data ingestion and graph construction must utilize streaming chunks, lazy frames, disk-backed serialization, and mini-batch neighbor sampling to prevent out-of-memory errors.
- **NFR-04: Modularity and Extensibility**: Architecture components (ingestion, schema, features, graph, detection, fusion, evaluation) must be strictly decoupled through explicit interfaces.
- **NFR-05: Code Quality**: All modules must include type annotations, comprehensive docstrings, and automated unit test coverage.

---

## 6. Scope Boundaries

### Delivered Implementation Scope
- Ingestion and validation of LANL `auth`, `flows`, `proc`, and `dns` datasets (`evaluation/redteam_inspection.py` for Red Team ground truth).
- Authentication behavioral baselines (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM`).
- A10 temporal heterogeneous `USER`/`HOST` graph construction, `HeteroGraphSAGE`, and `HeteroGAT` (`GATv2Conv`) training/validation pipeline.
- Phase 7.1 causal inference engine, Phase 7.2 7-command CLI (`graphsentinel replay`, `explain`, `dashboard`, etc.), Phase 7.3 causal explainability & candidate attack chains, and Phase 7.4 read-only local analyst dashboard.

### Deferred / Out-of-Scope
- Multimodal `flows` / `proc` / `dns` modeling and masked late-fusion engine (`fusion/`).
- D4 Test evaluation (`[1036800, 1296000)` remains quarantined/unevaluated) and training beyond GATv2 Epoch 2.
- Real-time kernel-level endpoint sensor drivers, live SIEM streaming, automated active host isolation, secondary datasets (DARPA OpTC), and TGN architectures.

---

## 7. Constraints and Assumptions
- Telemetry timestamps represent dataset-relative seconds rather than standardized UTC epochs.
- Network port identifiers can contain non-numeric or masked string representations and must not be coerced to standard integers.
- Red Team annotations represent sparse, partial positive ground truth; unmatched records are unknown rather than verified benign negatives.
- System execution is offline and batch-oriented on pre-recorded dataset logs.

---

## 8. Realized Verification Criteria Status
1. End-to-end validation, authentication feature extraction, baseline training, A10 GNN training through GATv2 Epoch 2, Validation evaluation, inference, and dashboard rendering executed within host commodity hardware bounds (`~14 GB` RAM, `RTX 3050 4 GB` VRAM).
2. Chronological split isolation and Test-period runtime blocking verified via `610+` automated tests (`pytest`) and `ruff check`.
3. Cross-modality fusion benchmarks remain deferred until multimodal `flows`/`proc` models are implemented; D4 Validation authentication comparison demonstrates higher `MRR` and `Recall@K` for GNNs than classical baselines, though absolute Validation recall remains modest and Test remains unevaluated.
