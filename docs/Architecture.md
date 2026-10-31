# System Architecture

**Status**: DRAFT v0.1  
**Purpose**: Detail the system architecture, tier responsibilities, embedded architectural diagrams, and the distinction between offline research prototypes and future live operational deployments.

---

## 1. Architectural Overview and Principles

GraphSentinel is engineered as a decoupled, layered framework designed to ingest, normalize, represent, model, and evaluate enterprise telemetry for lateral movement detection. The system follows five foundational architectural principles:
1. **Separation of Concerns**: Ingestion, schema normalization, representation engineering, model training, evidence fusion, and evaluation are partitioned into discrete, independently testable packages.
2. **Strict Chronological Data Isolation**: Telemetry streams are processed in forward temporal order. At no point may future temporal information inform past representation or model training.
3. **Ground Truth Isolation**: Positive compromise labels (Red Team events) enter exclusively into the evaluation harness via an isolated pathway; they are strictly barred from ingestion, feature engineering, and inference pipelines.
4. **Modality Agnosticism and Fault Tolerance**: Feature extractors and fusion engines treat individual telemetry modalities as optional components with explicit availability masks, preventing failure when telemetry sources are intermittent.
5. **Memory-Conscious Resource Management**: Mini-batch neighbor sampling, chunked iterators, and lazy stream processing allow complex graph operations to execute within constrained hardware environments (Intel i5-12500H, ~14 GB RAM, RTX 3050 4 GB VRAM).

---

## 2. Layered Architecture and Component Responsibilities

### 2.1 Ingestion & Validation Tier (`graphsentinel.ingestion`)
- **Parsers (`lanl/auth.py`, `lanl/flows.py`, `lanl/proc.py`, `lanl/redteam.py`)**: Stream large compressed raw files in manageable chunk sizes, parsing raw lines into typed records.
- **Validation Engine (`scripts/validate_data.py`)**: Verifies format integrity, validates non-null requirements, checks field delimiters, and confirms timestamp monotonicity.

### 2.2 Canonical Schema Tier (`graphsentinel.schema`)
- **Entities (`schema/entities.py`)**: Abstract references for `User`, `Host`, `Process`, and `Service` instances across all modalities.
- **Events (`schema/events.py`)**: Canonical `SecurityEvent` models encapsulating normalized attributes, preserving relative timestamps and string ports.
- **Enums (`schema/enums.py`)**: Enumerated definitions for event modalities, authentication protocols, logon types, and edge relationship types.

### 2.3 Representation Tier (`graphsentinel.features`, `graphsentinel.graph`)
- **Behavioral Feature Engineering (`features/`)**: Extracts historical tabular behavioral metrics per user and host over rolling temporal windows (e.g., authentication frequencies, logon failure rates, novel destination ratios).
- **Temporal Graph Construction (`graph/`)**: Builds dynamic heterogeneous interaction graphs, maintaining node attributes, edge types, and temporal timestamps for conversion into PyTorch Geometric (`torch_geometric.data.HeteroData`) format.

### 2.4 Modeling Tier (`graphsentinel.models`, `graphsentinel.detection`)
- **Behavioral Baselines (`models/`)**: Unsupervised anomaly detection models (Isolation Forest, One-Class SVM) that compute tabular behavioral outlier scores.
- **Relational Graph Models (`models/`)**: Inductive Graph Neural Networks (GraphSAGE link prediction, Graph Attention Networks) that generate node embeddings and score link formation anomalies.
- **Detection & Calibration Engine (`detection/`)**: Normalizes disparate score distributions, applies sigmoid scaling, and selects validation-optimal classification thresholds.

### 2.5 Fusion & Attack-Chain Tier (`graphsentinel.fusion`, `graphsentinel.attack_chain`)
- **Multimodal Evidence Fusion (`fusion/`)**: Combines calibrated behavioral, relational, and temporal anomaly scores using explicit missing-modality masks into a unified hybrid score: $S_{hybrid} = f(S_{behavior}, S_{graph}, S_{temporal})$.
- **Attack-Chain Correlator (`attack_chain/`)**: Clusters anomalous events across contiguous time windows to reconstruct multi-hop traversal paths and attacker campaigns.
- **Explainability (`explainability/`)**: Extracts relevant subgraphs and tabular feature attributions to provide interpretable context for security analysts.

### 2.6 Evaluation Tier (`graphsentinel.evaluation`)
- **Evaluation Harness (`evaluation/`)**: Executes chronological holdout testing, computing ranking metrics (PR-AUC), detection latency, and false positive metrics without temporal lookahead.
- **Ablation Suite**: Runs systematic comparisons across single-modality baselines and multimodal configurations over identical evaluation windows.

### 2.7 Interfaces Tier (`graphsentinel.cli`, `graphsentinel.dashboard`)
- **CLI Replay (`cli.py`, `scripts/replay.py`)**: Command-line interface for replaying historical events and visualizing detection timelines.
- **Dashboard (`dashboard/`)**: Lightweight web-based visualizer for reviewing alerted attack chains and inspecting anomalous subgraphs.

---

## 3. Embedded Architecture and Workflow Diagrams

### 3.1 System Architecture Diagram
```mermaid
flowchart TD
    subgraph Raw_Telemetry["Raw Telemetry Sources"]
        AUTH["Authentication Logs (auth)"]
        FLOWS["Network Flow Records (flows)"]
        PROC["Process Events (proc)"]
        REDTEAM["Red Team Compromise Labels (redteam)"]
    end

    subgraph Ingestion_Layer["Ingestion & Validation Tier"]
        INGEST["Chunked Stream Ingestion & Parsing"]
        VALIDATE["Data Integrity & Schema Validation"]
    end

    subgraph Schema_Layer["Canonical Representation"]
        NORM["Schema Normalization (SecurityEvent)"]
    end

    subgraph Feature_Graph_Layer["Representation Engineering Tier"]
        BEHAV_FEAT["Tabular Behavioral Features"]
        GRAPH_BUILD["Heterogeneous Temporal Graph Builder"]
    end

    subgraph Model_Layer["Modeling Tier"]
        BASE_MODELS["Behavioral Baselines (Isolation Forest / One-Class SVM)"]
        GNN_MODELS["Relational Graph Models (GraphSAGE / GAT)"]
    end

    subgraph Fusion_Layer["Inference & Reasoning Tier"]
        FUSION["Evidence Fusion (Late Fusion & Missing Modality Masking)"]
        CHAIN["Attack-Chain Correlation & Path Tracing"]
        EXPLAIN["Subgraph Explainability & Analyst Summaries"]
    end

    subgraph Interface_Layer["Analyst Interfaces"]
        CLI["CLI Timeline Replay"]
        DASH["Analyst Dashboard"]
    end

    subgraph Eval_Layer["Evaluation Pipeline (Isolated)"]
        EVAL["Chronological Leak-Free Evaluation Harness"]
        METRICS["PR-AUC, Latency & Ablation Metrics"]
    end

    AUTH --> INGEST
    FLOWS --> INGEST
    PROC --> INGEST
    INGEST --> VALIDATE
    VALIDATE --> NORM

    NORM --> BEHAV_FEAT
    NORM --> GRAPH_BUILD

    BEHAV_FEAT --> BASE_MODELS
    GRAPH_BUILD --> GNN_MODELS

    BASE_MODELS --> FUSION
    GNN_MODELS --> FUSION

    FUSION --> CHAIN
    CHAIN --> EXPLAIN
    EXPLAIN --> CLI
    EXPLAIN --> DASH

    %% Detection Scores to Evaluation
    FUSION --> EVAL
    CHAIN --> EVAL
    EVAL --> METRICS

    %% Ground truth STRICTLY to Evaluation via isolated dashed flow
    REDTEAM -.->|Sparse Partial Labels ONLY| EVAL
```

### 3.2 Data Flow Diagram
```mermaid
flowchart LR
    subgraph Files["Raw Input Files"]
        F_AUTH["auth.txt.gz"]
        F_FLOWS["flows.txt.gz"]
        F_PROC["proc.txt.gz"]
        F_RED["redteam.txt.gz"]
    end

    subgraph Parsing["Ingestion & Validation"]
        P_AUTH["Auth Parser"]
        P_FLOWS["Flows Parser"]
        P_PROC["Proc Parser"]
        P_RED["Red Team Loader"]
        V_REP["Validation Report"]
    end

    subgraph Normalization["Canonical Events"]
        EV_NORM["Normalized SecurityEvents"]
    end

    subgraph Splitting["Chronological Partition"]
        SPLIT["Chronological Split (Train / Val / Test)"]
    end

    subgraph Representations["Feature & Graph Generation"]
        FEAT["Tabular Features"]
        GRAPH["PyG Graph Snapshots"]
    end

    subgraph Scoring["Model Inference"]
        M_BASE["Baseline Scorer"]
        M_GNN["GNN Link Scorer"]
        SCORES["Unified Anomaly Scores"]
    end

    subgraph Assessment["Evaluation"]
        EVAL_ENG["Evaluation Engine"]
        OUT_METRICS["Ablation & Ranking Metrics"]
    end

    F_AUTH --> P_AUTH
    F_FLOWS --> P_FLOWS
    F_PROC --> P_PROC
    F_RED --> P_RED

    P_AUTH --> V_REP
    P_FLOWS --> V_REP
    P_PROC --> V_REP

    P_AUTH --> EV_NORM
    P_FLOWS --> EV_NORM
    P_PROC --> EV_NORM

    EV_NORM --> SPLIT

    SPLIT --> FEAT
    SPLIT --> GRAPH

    FEAT --> M_BASE
    GRAPH --> M_GNN

    M_BASE --> SCORES
    M_GNN --> SCORES

    SCORES --> EVAL_ENG
    P_RED -.->|Evaluation Ground Truth ONLY| EVAL_ENG
    EVAL_ENG --> OUT_METRICS
```

### 3.3 Pipeline Workflow Diagram
```mermaid
flowchart TD
    S01["Step 1: Raw Telemetry Ingestion (Streaming auth, flows, proc, redteam)"]
    S02["Step 2: Schema & Monotonicity Validation (Data integrity audits)"]
    S03["Step 3: Canonical Event Normalization (SecurityEvent, string ports, relative time)"]
    S04["Step 4: Chronological Splitting (Train / Validation / Test temporal cutoffs)"]
    S05["Step 5: Feature & Graph Construction (Tabular behavioral profiles & PyG graphs)"]
    S06["Step 6: Baseline Behavioral Modeling (Fit Isolation Forest / One-Class SVM on Train)"]
    S07["Step 7: Relational GNN Learning (Train GraphSAGE / GAT link prediction on Train)"]
    S08["Step 8: Evidence Fusion & Calibration (Tune fusion weights & thresholds on Val)"]
    S09["Step 9: Attack-Chain Correlation (Temporal multi-hop path tracing on detections)"]
    S10["Step 10: Chronological Evaluation & Ablations (Evaluate Test split, PR-AUC, latency)"]

    S01 --> S02
    S02 --> S03
    S03 --> S04
    S04 --> S05
    S05 --> S06
    S05 --> S07
    S06 --> S08
    S07 --> S08
    S08 --> S09
    S09 --> S10
```

### 3.4 Graph Schema Diagram
```mermaid
classDiagram
    class USER {
        +string user_id
        +string domain
    }
    class HOST {
        +string host_id
        +string ip_address
    }
    class PROCESS {
        +string process_name
        +int process_id
    }
    class SERVICE["SERVICE (where supported by data)"] {
        +string service_name
        +string port_id
    }

    USER --> HOST : AUTHENTICATED_TO
    HOST --> HOST : CONNECTED_TO
    USER --> PROCESS : EXECUTED
    HOST --> PROCESS : EXECUTED
    HOST --> SERVICE : CONNECTED_TO
    PROCESS --> PROCESS : SPAWNED (only if parent-child supported; not default)
```

### 3.5 Evaluation Protocol Flow Diagram
```mermaid
flowchart LR
    subgraph Timeline["Chronological Telemetry Stream (T_0 -> T_max)"]
        direction LR
        P_TRAIN["Train Partition (T_0 to T_1)"]
        P_VAL["Validation Partition (T_1 to T_2)"]
        P_TEST["Test Partition (T_2 to T_max)"]
    end

    subgraph Train_Stage["Training Phase"]
        FIT_PRE["Fit Preprocessing & Scalers"]
        FIT_MODEL["Fit Baseline & GNN Models"]
    end

    subgraph Val_Stage["Validation Phase"]
        APPLY_VAL["Transform Val with Train Preprocessors"]
        INFER_VAL["Compute Model Val Scores"]
        CALIB["Fit Score Calibration & Decision Thresholds"]
    end

    subgraph Test_Stage["Testing Phase"]
        APPLY_TEST["Transform Test with Train Preprocessors"]
        INFER_TEST["Compute Model Test Scores"]
        EVAL_METRICS["Single Test Evaluation (PR-AUC, Latency, Ablations)"]
    end

    P_TRAIN --> FIT_PRE
    FIT_PRE --> FIT_MODEL

    P_VAL --> APPLY_VAL
    FIT_PRE -.->|Frozen Scalers| APPLY_VAL
    APPLY_VAL --> INFER_VAL
    FIT_MODEL -.->|Frozen Models| INFER_VAL
    INFER_VAL --> CALIB

    P_TEST --> APPLY_TEST
    FIT_PRE -.->|Frozen Scalers| APPLY_TEST
    APPLY_TEST --> INFER_TEST
    FIT_MODEL -.->|Frozen Models| INFER_TEST
    CALIB -.->|Frozen Thresholds| EVAL_METRICS
    INFER_TEST --> EVAL_METRICS
```

### 3.6 Fusion Engine Design Diagram
```mermaid
flowchart TD
    subgraph Inputs["Modality Anomaly Scores (Design, not a validated detector)"]
        S_BEH["Behavioral Anomaly Score (S_behavior)"]
        S_GRP["Relational Graph Link Score (S_graph)"]
        S_TMP["Temporal Sequence Score (S_temporal)"]
        M_IND["Missing-Modality Mask Vector [m_auth, m_flow, m_proc]"]
    end

    subgraph Normalization["Score Calibration & Scaling"]
        NORM_BEH["Validation Scaler / Sigmoid Normalization"]
        NORM_GRP["Validation Scaler / Sigmoid Normalization"]
        NORM_TMP["Validation Scaler / Sigmoid Normalization"]
    end

    subgraph Weighting["Masked Late Fusion"]
        APPLY_MASK["Dynamic Weight Re-normalization based on Mask"]
        COMBINE["Weighted Combination: S_hybrid = w_b*S_b + w_g*S_g + w_t*S_t"]
    end

    subgraph Decision["Thresholding & Alert Dispatch"]
        THRESH["Validation-Fitted Threshold (tau_val)"]
        ALERT["Security Alert / Attack Chain Input"]
    end

    S_BEH --> NORM_BEH
    S_GRP --> NORM_GRP
    S_TMP --> NORM_TMP

    NORM_BEH --> APPLY_MASK
    NORM_GRP --> APPLY_MASK
    NORM_TMP --> APPLY_MASK
    M_IND --> APPLY_MASK

    APPLY_MASK --> COMBINE
    COMBINE --> THRESH
    THRESH --> ALERT
```

### 3.7 Module Dependency Hierarchy Diagram
```mermaid
flowchart TD
    UTILS["utils (Shared base helpers)"]
    SCHEMA["schema (Canonical entity & event models)"]
    INGEST["ingestion (Parsers & chunked stream loaders)"]
    FEAT["features (Tabular profiling & windowing)"]
    GRAPH["graph (PyG converters & graph snapshots)"]
    MODELS["models (Model architectures: IF, OC-SVM, GraphSAGE, GAT)"]
    DETECTION["detection (Scorers, calibrators & thresholds)"]
    FUSION["fusion (Multimodal evidence fusion engine)"]
    CHAIN["attack_chain (Temporal correlation & clustering)"]
    EXPLAIN["explainability (Subgraph explanations & summaries)"]
    EVAL["evaluation (Chronological metrics & ablations)"]
    CLI["cli & scripts (CLI entrypoints & replay)"]
    DASH["dashboard (Analyst web interface)"]

    %% Allowed dependency hierarchy
    SCHEMA --> UTILS
    INGEST --> SCHEMA
    INGEST --> UTILS

    FEAT --> SCHEMA
    FEAT --> UTILS

    GRAPH --> SCHEMA
    GRAPH --> UTILS

    MODELS --> UTILS
    MODELS --> GRAPH
    MODELS --> FEAT

    DETECTION --> MODELS
    DETECTION --> SCHEMA

    FUSION --> DETECTION
    FUSION --> SCHEMA

    CHAIN --> FUSION
    CHAIN --> GRAPH

    EXPLAIN --> CHAIN
    EXPLAIN --> MODELS

    EVAL --> FUSION
    EVAL --> DETECTION
    EVAL --> SCHEMA

    CLI --> EVAL
    CLI --> CHAIN
    CLI --> FUSION

    DASH --> EVAL
    DASH --> CHAIN
    DASH --> EXPLAIN
```

### 3.8 Phased Roadmap Diagram
```mermaid
flowchart TD
    P00["Phase 0: Environment Audit & Toolchain Verification"]
    G00{"Gate 0: PyTorch, PyG, CUDA & RAM constraints verified"}

    P01["Phase 1: Foundation & Repository Structure"]
    G01{"Gate 1: Schema definitions, base classes & structure tests pass"}

    P02["Phase 2: Ingestion & Telemetry Validation"]
    G02{"Gate 2: Streaming parsers validated against sample datasets"}

    P03["Phase 3: Red Team Inspection & Protocol Freeze"]
    G03{"Gate 3: Evaluation ground truth isolated & split points frozen"}

    P04["Phase 4: Behavioral Profiling & Baseline Models"]
    G04{"Gate 4: Isolation Forest & One-Class SVM trained on train split"}

    P05["Phase 5: Graph Representation & GraphSAGE Link Prediction"]
    G05{"Gate 5: GraphSAGE mini-batch link prediction working on auth graph"}

    P06["Phase 6: Multimodal Window Alignment (Proc & Flows)"]
    G06{"Gate 6: Temporal co-occurrence alignment across modalities verified"}

    P07["Phase 7: GAT, OC-SVM & Single-Modality Ablations"]
    G07{"Gate 7: Relational models and baseline ablations fully benchmarked"}

    P08["Phase 8: Multimodal Evidence Fusion & Temporal Chains"]
    G08{"Gate 8: Late-fusion engine & multi-hop correlation functional"}

    P09["Phase 9: Early-Detection Metrics & Error Analysis"]
    G09{"Gate 9: Hop-index feasibility resolved & detection latency computed"}

    P10["Phase 10: CLI Replay, Analyst Dashboard & Final Report"]
    G10{"Gate 10: End-to-end replay verified & technical documentation complete"}

    P00 --> G00
    G00 --> P01
    P01 --> G01
    G01 --> P02
    P02 --> G02
    G02 --> P03
    P03 --> G03
    G03 --> P04
    P04 --> G04
    G04 --> P05
    P05 --> G05
    G05 --> P06
    P06 --> G06
    G06 --> P07
    P07 --> G07
    G07 --> P08
    P08 --> G08
    G08 --> P09
    P09 --> G09
    G09 --> P10
    P10 --> G10
```

---

## 4. Offline Prototype vs. Live Operational Deployment Distinction

It is vital to distinguish the design decisions of the current offline research prototype from a hypothetical enterprise live operational deployment:

| Dimension | Offline Research Prototype (Current) | Live Operational Deployment (Future) |
| :--- | :--- | :--- |
| **Data Ingestion** | Batch streaming over pre-collected `.txt.gz` log archives via chunked iterators. | Continuous real-time streaming via message queues (e.g., Apache Kafka) connected to event brokers and SIEM pipelines. |
| **Time Reference** | Dataset-relative integer seconds ($0, 1, 2, \dots$) normalized per dataset release. | Standardized UTC timestamps with microsecond resolution and clock drift reconciliation across endpoints. |
| **Graph Construction** | Discrete temporal window snapshots built sequentially on disk / memory using PyTorch Geometric `HeteroData`. | Distributed dynamic graph storage (e.g., streaming graph database or in-memory graph index) supporting continuous edge updates. |
| **Model Inference** | Chunk-based offline scoring over chronological validation and test partitions. | Asynchronous sub-second scoring pipeline evaluating streaming authentication events via GPU-accelerated microservices. |
| **Ground Truth** | Static Red Team compromise events isolated exclusively for offline holdout evaluation. | Continuous human-in-the-loop analyst feedback, ticket resolutions, and verified intrusion incident reports. |
| **Resource Environment** | Local workstation bound (Intel i5-12500H, ~14 GB RAM, NVIDIA RTX 3050 4 GB VRAM). | Horizontally scalable cloud/cluster infrastructure with dedicated high-VRAM GPU nodes and distributed object storage. |
