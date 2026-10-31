# Data Flow Diagram

This diagram details the file-level transformation flow of GraphSentinel. Raw input files are parsed and validated, generating data validation reports. Events are normalized into canonical structures, partitioned along strict chronological boundaries, and passed into downstream feature generators, graph snapshots, models, and anomaly scoring pipelines for final evaluation.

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
