# Product Requirements Document (PRD)

**Status**: DRAFT v0.1  
**Purpose**: Define the product vision, user personas, problem space, functional requirements (FR-01 through FR-15), non-functional requirements, constraints, and success criteria for GraphSentinel.

---

## 1. Product Vision
GraphSentinel is an open, multimodal, temporal graph-learning framework engineered to detect stealthy lateral movement across enterprise IT environments. By fusing tabular behavioral anomaly detection with relational graph neural networks over temporal telemetry streams, GraphSentinel aims to identify adversary hops with high precision and low detection latency while maintaining reproducible, leak-free evaluation integrity.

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
- **FR-06: Heterogeneous Temporal Graph Construction**: The system shall dynamically construct heterogeneous graphs containing `USER`, `HOST`, `PROCESS`, and (where data supports) `SERVICE` nodes, linked by directed relational interaction edges.
- **FR-07: Behavioral Baseline Modeling**: The system shall fit unsupervised baseline anomaly detection models (Isolation Forest and One-Class SVM) strictly on training partition behavioral representations.
- **FR-08: Relational Graph Neural Network Modeling**: The system shall train inductive Graph Neural Network models (GraphSAGE link prediction and Graph Attention Networks) to score structural edge anomalies across communication graphs.
- **FR-09: Multimodal Evidence Late Fusion**: The system shall combine behavioral, relational graph, and temporal anomaly scores into a composite anomaly score $S_{hybrid}$, utilizing explicit missing-modality indicator masking.
- **FR-10: Score Calibration and Threshold Optimization**: The system shall calibrate anomaly scores and optimize classification decision thresholds exclusively on the validation split.
- **FR-11: Temporal Attack-Chain Correlation**: The system shall cluster anomalous events occurring across temporally adjacent windows into multi-hop attack paths.
- **FR-12: Leak-Free Evaluation Engine**: The system shall evaluate models on the test split in a single forward pass, calculating Precision-Recall AUC (PR-AUC) and ranking metrics.
- **FR-13: Early-Detection Metric Evaluation**: The system shall compute detection latency from initial compromise; if data allows, it shall evaluate the hop index metric under an explicit feasibility gate.
- **FR-14: Systematic Modality Ablation**: The system shall execute comparative evaluations across single-modality and multimodal configurations under identical evaluation windows.
- **FR-15: Analyst Interface and Replay**: The system shall provide an interactive CLI timeline replay harness and a lightweight analytical dashboard for alert inspection.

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

### In-Scope (Tier 1 Implementation)
- Ingestion and validation of LANL `auth`, `flows`, `proc`, and `redteam` datasets.
- Tabular behavioral feature engineering and baseline models (Isolation Forest, One-Class SVM).
- Dynamic graph construction and GraphSAGE link prediction.
- Multimodal late-fusion engine with missing-modality indicator masks.
- Chronological evaluation harness with PR-AUC, detection latency, and modality ablations.
- Interactive CLI replay tool.

### Out-of-Scope (Tier 2 / Future Extensions)
- Real-time kernel-level endpoint sensor drivers.
- Live streaming SIEM integration (Splunk, Elastic, Microsoft Sentinel).
- Automated active response or host isolation agents.
- Secondary dataset ingestion (e.g., DARPA OpTC) prior to Tier 1 validation.
- Advanced temporal continuous-time architectures (e.g., Temporal Graph Networks - TGN).

---

## 7. Constraints and Assumptions
- Telemetry timestamps represent dataset-relative seconds rather than standardized UTC epochs.
- Network port identifiers can contain non-numeric or masked string representations and must not be coerced to standard integers.
- Red Team annotations represent sparse, partial ground truth; unlabeled records cannot be assumed to be benign.
- System execution is offline and batch-oriented on pre-recorded dataset logs.

---

## 8. Success Criteria
1. Execution of end-to-end data validation, feature extraction, model training, and evaluation without encountering memory exhaustion on the specified hardware constraint.
2. The pipeline is designed to prevent leakage across chronological splits, verified by dedicated tests (to be written).
3. Quantifiable ablation results benchmarking individual modalities against the hybrid fusion pipeline under frozen evaluation windows.
