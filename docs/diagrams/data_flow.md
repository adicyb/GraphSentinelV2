# Data Flow Diagram

This diagram details the file-level transformation flow realized in GraphSentinel. All four raw telemetry archives (`auth`, `flows`, `proc`, `dns`) undergo schema validation (`scripts/validate_data.py`); downstream modeling, A10 graph construction, baseline features, causal inference, explainability, and candidate attack chains consume **authentication (`auth`) telemetry only**, while `flows`/`proc`/`dns` modeling and late fusion remain deferred. The D4 Test partition (`[1036800, 1296000)`) has not been evaluated by GNNs.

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
