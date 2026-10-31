# System Architecture Diagram

This diagram illustrates the layered end-to-end architecture of GraphSentinel. Raw telemetry streams flow through ingestion, validation, and schema normalization into feature engineering and dynamic graph construction. In the modeling tier, behavioral and relational graph models operate in parallel, feeding into the evidence fusion and attack-chain correlation engine, which surfaces detections to analyst interfaces. Crucially, Red Team ground truth labels enter **exclusively** into the evaluation pipeline via a visibly isolated path, ensuring complete separation from feature extraction, graph construction, and model inference.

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
