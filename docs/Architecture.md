# System Architecture

**Project Title**: GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks  
**Status**: Synchronized (Final Scope — Distinguishing Implemented A10 Auth + Phase 7.4 System from Deferred Multimodal Fusion)  
**Research Question**: *Can temporal heterogeneous graph learning improve the identification and ranking of suspicious authentication activity in enterprise networks, while supporting the reconstruction and analysis of potential lateral-movement attack chains?*  
**Purpose**: Detail the implemented GraphSentinel architecture around its three core contributions, explicitly separating realized authentication-only A10 components from deferred `flows`/`proc` fusion and unexecuted Test evaluation.

---

## 1. Architectural Overview and Principles

GraphSentinel is engineered as a decoupled, layered framework structured around three core contributions: (1) causal temporal heterogeneous graph learning using `HeteroGraphSAGE` and `HeteroGAT` (`GATv2Conv`), (2) event-level anomaly ranking via graph-based detection and behavioral baselines (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM`), and (3) temporal attack-chain reconstruction (`correlative_candidate_only`) and analyst-facing explanations, with clearly stated evaluation limitations (modest Validation recall, paused training after GATv2 Epoch 2, zero GNN Test evaluation, and unvalidated multi-hop detection accuracy). Core implemented principles:
1. **Separation of Concerns**: Ingestion, canonical schemas, behavioral features, temporal heterogeneous graph construction, GNN/baseline models, offline inference, explainability, attack-chain correlation, CLI, read-only dashboard, and evaluation reside in decoupled packages under `src/graphsentinel/`.
2. **Strict Chronological Isolation**: `TemporalGraphTracker`, `HeteroNeighborSampler`, `TemporalInferenceEngine`, and `CausalSubgraphExtractor` enforce strict causal `t' < t` score-before-update boundaries.
3. **Ground Truth Quarantine**: Sparse Red Team compromise labels enter exclusively through isolated evaluation modules (`evaluation/redteam_inspection.py`) and never reach training, inference, explainability, CLI, or dashboard runtime paths.
4. **Authentication-Only Evaluated Scope & Deferred Multimodal Fusion**: While raw streaming ingestion parsers exist for `auth`, `flows`, `proc`, and `dns`, **all implemented feature extractors, temporal graphs, baselines, and GNN models evaluate authentication (`auth`) telemetry only**. Network-flow and process telemetry are not fused, and `src/graphsentinel/fusion/__init__.py` remains a deferred placeholder stub.
5. **Memory-Conscious Execution**: Chunked readers, D4 binary event shards (`training/stream_cache.py`), custom causal CSR neighborhood sampling (`HeteroNeighborSampler`), and recursive midpoint splitting (`e_subbatch_target = 90,000`) run reliably on commodity hardware (`Intel i5-12500H`, `~14 GB` RAM, `RTX 3050 4 GB` VRAM).

---

## 2. Layered Architecture and Component Responsibilities

### 2.1 Ingestion & Validation Tier (`graphsentinel.ingestion`)
- **Active Authentication Reader (`lanl/auth.py`)**: Streams compressed `auth.txt.gz` logs into `AuthEvent` records.
- **Validation-Only Readers (`lanl/flows.py`, `lanl/proc.py`, `lanl/dns.py`)**: Used by `scripts/validate_data.py` and ingestion tests; not connected to downstream models.
- **Legacy Stub (`lanl/redteam.py`)**: Empty placeholder stub; actual Red Team ground-truth parsing lives in `evaluation/redteam_inspection.py` (`read_redteam`).

### 2.2 Canonical Schema Tier (`graphsentinel.schema`)
- **Entities (`schema/entities.py`)**: Typed canonical references (`User`, `Host`, etc.).
- **Events (`schema/events.py`)**: Canonical telemetry event models preserving dataset-relative integer timestamps and string ports.
- **Enums (`schema/enums.py`)**: Enumerated telemetry orientations, logon types, relation types, and D4 `SplitPartition` definitions.

### 2.3 Representation Tier (`graphsentinel.features`, `graphsentinel.graph`)
- **Behavioral Feature Engineering (`features/behavioral.py`)**: 35-feature `StreamingBehavioralExtractor` over `auth` orientations for tabular baselines.
- **Edge Standardization (`features/edge_standardizer.py`)**: D4 training-only `EdgeFeatureStandardizer` (`models/edge_standardizer.pt`).
- **A10 Temporal Heterogeneous Graph (`graph/`)**: `USER` and `HOST` nodes with `R1` (`USER -> dst HOST`), `R2` (`USER -> src HOST`), `R3` (`src HOST -> dst HOST`), and explicit reverse channels (`R1_rev`, `R2_rev`, `R3_rev`), backed by compact CSR storage and `HeteroNeighborSampler`.

### 2.4 Modeling & Inference Tier (`graphsentinel.models`, `graphsentinel.detection`)
- **Behavioral Baselines (`models/`)**: `FirstSeenEdge` (`R3`), `IsolationForest`, and `OneClassSVM` (`20,000`-row train subsample).
- **A10 Heterogeneous GNNs (`models/`)**: `HeteroGraphSAGE` (`EdgeConditionedSAGEConv`) and `HeteroGAT` (`GATv2Conv`, 4 heads) with 192D tripartite MLP `TripartiteEventScoringHead` trained via `MarginRankingLoss`. Training is currently paused after `GATv2 Epoch 2`.
- **Causal Inference (`detection/inference.py`)**: `CheckpointPredictor` (`v1.0–v1.4` checkpoints), `TemporalInferenceEngine` with score-before-update atomicity, deterministic daily `TopKAlertBuffer`, and strict `[1036800, 1296000)` Test-period rejection.

### 2.5 Explainability, Attack Chains & Deferred Fusion (`graphsentinel.explainability`, `graphsentinel.attack_chain`, `graphsentinel.fusion`)
- **Multimodal Evidence Fusion (`fusion/__init__.py`)**: **Deferred / not implemented** (stub only).
- **Causal Explainability (`explainability/`)**: `CausalSubgraphExtractor` (`lookup_user`/`lookup_host` read-only queries), `GATAttentionExtractor` (`score_invariance_verified` kept distinct from `recomputed_score_parity_status="not_verified"`), replay coverage states (`coverage_verified` / `coverage_assumed` / `coverage_incomplete`), and conservative low-confidence MITRE ATT&CK candidates (`T1078`, `T1021`).
- **Candidate Attack-Chain Correlator (`attack_chain/reconstructor.py`)**: Chronologically links shared-user/host alerts strictly as `correlative_candidate_only` (`is_confirmed_lateral_movement=false`).

### 2.6 Evaluation Tier (`graphsentinel.evaluation`)
- **Evaluation Harness (`evaluation/`)**: Leak-free `StreamingPartitionEvaluator` with deterministic `SortKey6` ranking tie-breaking, computing `Recall@K` (`K in {50, 100, 500, 1000}` alerts/day) and `MRR` over Validation `LogOn` pools. PR-AUC, ROC-AUC, true FPR, and hop-index metrics are prohibited/dropped (`Evaluation_Protocol.md`). D4 Test has not been evaluated.

### 2.7 Interfaces Tier (`graphsentinel.cli`, `graphsentinel.dashboard`)
- **7-Command CLI (`src/graphsentinel/cli.py`, `python -m graphsentinel`)**: Implements `validate`, `score`, `replay`, `alerts`, `status`, `explain`, and `dashboard`. Legacy `scripts/replay.py` and `scripts/build_graphs.py` remain unlinked `NotImplementedError` stubs.
- **Read-Only SOC Dashboard (`dashboard/`)**: Localhost (`127.0.0.1`) HTTP server (`GET`/`HEAD` only, Jinja2 `autoescape=True`, CSP `script-src 'none'`, causal/duplicate-ID integrity checks, persistent `SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS` banner when viewing synthetic demo bundles).

---

## 3. Architecture and Workflow Diagrams

### 3.1 Implemented System Architecture Diagram
```mermaid
flowchart TD
    subgraph Raw_Telemetry["Raw Telemetry Sources"]
        AUTH["Authentication Logs (auth - Active)"]
        FLOWS["Network Flows / Proc / DNS (Validation Only)"]
        REDTEAM["Red Team Labels (Isolated Evaluation Only)"]
    end

    subgraph Ingestion_Layer["Ingestion & Canonical Tier"]
        INGEST["Chunked Stream Ingestion (ingestion/lanl/)"]
        NORM["Canonical Schemas (AuthEvent, EntityRef)"]
    end

    subgraph Feature_Graph_Layer["Representation Engineering Tier (Auth Only)"]
        BEHAV_FEAT["35D Behavioral Features (features/)"]
        GRAPH_BUILD["A10 USER/HOST Temporal CSR Graph (graph/)"]
    end

    subgraph Model_Layer["Modeling & Inference Tier"]
        BASE_MODELS["Baselines (FirstSeenEdge / IF / OC-SVM)"]
        GNN_MODELS["A10 GNNs (HeteroGraphSAGE / HeteroGAT)"]
        INFER["Causal Inference Engine (detection/inference.py)"]
    end

    subgraph Analyst_Layer["Explainability, Chains & Interfaces (Phases 7.1-7.4)"]
        EXPLAIN["Causal Subgraph, GAT Attention & Candidate MITRE"]
        CHAIN["Correlative Candidate Chains (Not Confirmed LM)"]
        CLI["7-Command CLI (src/graphsentinel/cli.py)"]
        DASH["Read-Only Localhost Dashboard (dashboard/)"]
    end

    subgraph Eval_Layer["Evaluation Pipeline (Isolated)"]
        EVAL["StreamingPartitionEvaluator (Validation Only so far)"]
        METRICS["Recall@K (50..1000) & MRR (No PR-AUC / FPR / Test)"]
    end

    AUTH --> INGEST
    FLOWS --> INGEST
    INGEST --> NORM

    NORM --> BEHAV_FEAT
    NORM --> GRAPH_BUILD

    BEHAV_FEAT --> BASE_MODELS
    GRAPH_BUILD --> GNN_MODELS

    GNN_MODELS --> INFER
    BASE_MODELS --> EVAL
    GNN_MODELS --> EVAL
    INFER --> EXPLAIN
    INFER --> CHAIN
    INFER --> CLI
    EXPLAIN --> DASH
    CHAIN --> DASH
    CLI --> DASH
    EVAL --> METRICS

    REDTEAM -.->|Sparse Partial Labels ONLY| EVAL
```

### 3.2 Data Flow Diagram
```mermaid
flowchart LR
    subgraph Files["Raw Input Files (data/raw/lanl/)"]
        F_AUTH["auth.txt.gz (Active)"]
        F_FLOWS["flows.txt.gz (Validation-Only)"]
        F_PROC["proc.txt.gz (Validation-Only)"]
        F_DNS["dns.txt.gz (Validation-Only)"]
        F_RED["redteam.txt.gz (Isolated Eval Only)"]
    end

    subgraph Parsing["Ingestion & Validation"]
        P_AUTH["Auth Parser"]
        P_FLOWS["Flows Parser"]
        P_PROC["Proc Parser"]
        P_DNS["DNS Parser"]
        P_RED["Red Team Loader (evaluation/)"]
        V_REP["Validation Reports (Schema Audits)"]
    end

    subgraph Normalization["Canonical Authentication Events"]
        EV_NORM["AuthEvent (Dataset-Relative Time, String Ports)"]
    end

    subgraph Splitting["Frozen D4 Chronological Split"]
        SPLIT["Train [0, 691200) / Val [691200, 1036800) / Test [1036800, 1296000) (Test Not Evaluated)"]
    end

    subgraph Representations["Auth-Only Feature & Graph Representation"]
        FEAT["35D Causal Behavioral Features (Auth)"]
        GRAPH["A10 USER/HOST Temporal CSR Graph + Train EdgeFeatureStandardizer (LogOn)"]
    end

    subgraph Scoring["Models & Causal Inference (Phases 5.3, 6.4-6.5, 7.1)"]
        M_BASE["Baselines (FirstSeenEdge / IF / OC-SVM)"]
        M_GNN["A10 GNNs (HeteroGraphSAGE / HeteroGAT, Paused Ep2)"]
        INFER["TemporalInferenceEngine + Daily TopKAlertBuffer"]
    end

    subgraph Analyst["Explainability, Chains & Evaluation (Phases 7.2-7.4)"]
        EXPLAIN["Causal Subgraph, GAT Attention & Conservative T1078/T1021"]
        CHAIN["Correlative Candidate Attack Chains (Never Confirmed LM)"]
        DASH["7-Command CLI & Read-Only Local SOC Dashboard"]
        EVAL_ENG["StreamingPartitionEvaluator (Validation Only for GNNs)"]
        OUT_METRICS["Daily Recall@K (50..1000) & Global MRR (No PR-AUC / FPR / Latency)"]
    end

    F_AUTH --> P_AUTH
    F_FLOWS --> P_FLOWS
    F_PROC --> P_PROC
    F_DNS --> P_DNS
    F_RED --> P_RED

    P_AUTH --> V_REP
    P_FLOWS --> V_REP
    P_PROC --> V_REP
    P_DNS --> V_REP

    P_AUTH --> EV_NORM
    EV_NORM --> SPLIT

    SPLIT --> FEAT
    SPLIT --> GRAPH

    FEAT --> M_BASE
    GRAPH --> M_GNN

    M_GNN --> INFER
    M_BASE --> EVAL_ENG
    M_GNN --> EVAL_ENG
    INFER --> EXPLAIN
    INFER --> CHAIN
    EXPLAIN --> DASH
    CHAIN --> DASH
    P_RED -.->|Sparse Partial Val Labels ONLY| EVAL_ENG
    EVAL_ENG --> OUT_METRICS
```

### 3.3 Historical Pipeline Diagram *(Auth Subset Realized; Fusion Deferred)*
```mermaid
flowchart TD
    S01["Step 1: Raw Telemetry Ingestion (auth active; flows/proc validation-only)"]
    S02["Step 2: Schema & Monotonicity Validation (Data integrity audits)"]
    S03["Step 3: Canonical Event Normalization (AuthEvent, string ports, relative time)"]
    S04["Step 4: Chronological Splitting (D4 Train / Validation / Test cutoffs)"]
    S05["Step 5: Representation (35D Auth Baselines & A10 USER/HOST CSR Graph)"]
    S06["Step 6: Baselines (FirstSeenEdge / Isolation Forest / One-Class SVM on Train)"]
    S07["Step 7: Relational GNN Learning (GraphSAGE / GATv2 on Train LogOn; paused Ep2)"]
    S08["Step 8: Validation Recall@K / MRR Selection (Fusion Deferred)"]
    S09["Step 9: Offline Inference, Explainability & Correlative Candidate Chains (Phase 7.1-7.3)"]
    S10["Step 10: Local Read-Only Dashboard (Phase 7.4; D4 Test Not Evaluated)"]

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

### 3.4 Target Graph Schema Diagram *(A10 Implemented `USER`/`HOST`; `PROCESS`/`SERVICE` Deferred)*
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
    class SERVICE["SERVICE (deferred)"] {
        +string service_name
        +string port_id
    }

    USER --> HOST : AUTHENTICATED_TO
    HOST --> HOST : CONNECTED_TO
    USER --> PROCESS : EXECUTED
    HOST --> PROCESS : EXECUTED
    HOST --> SERVICE : CONNECTED_TO
    PROCESS --> PROCESS : SPAWNED (deferred)
```

### 3.5 Evaluation Protocol Flow Diagram
```mermaid
flowchart LR
    subgraph Timeline["Chronological Telemetry Stream (T_0 -> T_max)"]
        direction LR
        P_TRAIN["Train Partition (T_0 to T_1)"]
        P_VAL["Validation Partition (T_1 to T_2)"]
        P_TEST["Test Partition (T_2 to T_max, Quarantined)"]
    end

    subgraph Train_Stage["Training Phase"]
        FIT_PRE["Fit Preprocessing & Scalers"]
        FIT_MODEL["Fit Baseline & GNN Models"]
    end

    subgraph Val_Stage["Validation Phase"]
        APPLY_VAL["Transform Val with Train Preprocessors"]
        INFER_VAL["Compute Model Val Scores"]
        CALIB["Select Operating Budgets (Recall@K / MRR; Recall@100)"]
    end

    subgraph Test_Stage["Testing Phase (Not Executed)"]
        APPLY_TEST["Transform Test with Train Preprocessors"]
        INFER_TEST["Compute Model Test Scores"]
        EVAL_METRICS["Single Test Evaluation (Recall@K / MRR — Pending)"]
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

### 3.6 Historical Fusion Engine Design Diagram *(Deferred / Not Implemented)*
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
    FUSION["fusion (Deferred multimodal fusion stub)"]
    CHAIN["attack_chain (Correlative candidate chains)"]
    EXPLAIN["explainability (Causal subgraph & attention summaries)"]
    EVAL["evaluation (Chronological Recall@K & MRR metrics)"]
    CLI["cli & scripts (7-command CLI & training/eval drivers)"]
    DASH["dashboard (Read-only local SOC dashboard)"]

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
    CLI --> EXPLAIN

    DASH --> EVAL
    DASH --> CHAIN
    DASH --> EXPLAIN
```

### 3.8 Historical Phase 0–10 Roadmap Diagram *(See `docs/Phases.md` for Realized Status)*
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

    P06["Phase 6 (Deferred): Multimodal Window Alignment (Proc & Flows)"]
    G06{"Gate 6: Deferred"}

    P07["Phase 7: GATv2 (Auth Implemented; Multimodal Ablations Deferred)"]
    G07{"Gate 7: Auth Val benchmarked; multimodal deferred"}

    P08["Phase 8 (Fusion Deferred; Candidate Chains Implemented)"]
    G08{"Gate 8: Fusion deferred; candidate chains active"}

    P09["Phase 9 (Superseded): Hop-index dropped; PR-AUC prohibited; latency uncomputed"]
    G09{"Gate 9: Superseded by D2 / D4"}

    P10["Phase 10 (Realized in Phases 7.1-7.4): CLI, Explainability & Read-Only Dashboard"]
    G10{"Gate 10: Local CLI & read-only dashboard verified"}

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
| **Model Inference** | Chunk-based offline scoring over pre-Test streams and the chronological D4 Validation partition (D4 Test remains quarantined / unevaluated for GNNs). | Asynchronous sub-second scoring pipeline evaluating streaming authentication events via GPU-accelerated microservices. |
| **Ground Truth** | Static Red Team compromise events isolated exclusively for offline holdout evaluation. | Continuous human-in-the-loop analyst feedback, ticket resolutions, and verified intrusion incident reports. |
| **Resource Environment** | Local workstation bound (Intel i5-12500H, ~14 GB RAM, NVIDIA RTX 3050 4 GB VRAM). | Horizontally scalable cloud/cluster infrastructure with dedicated high-VRAM GPU nodes and distributed object storage. |
