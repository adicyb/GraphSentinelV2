# System Architecture Diagram

This diagram illustrates the **implemented authentication-only GraphSentinel architecture** alongside validation-only telemetry parsers and deferred multimodal fusion. Raw `auth` streams flow through canonical normalization (`AuthEvent`), 35D behavioral extraction (for classical baselines), and the frozen A10 `USER`/`HOST` temporal CSR graph (`HeteroGraphSAGE` / `HeteroGAT`). Trained GNN checkpoints drive causal inference (`TemporalInferenceEngine`), explainability (`AlertExplainer`), `correlative_candidate_only` chains (`AttackChainReconstructor`), the 7-command CLI, and the read-only localhost analyst dashboard. Isolated Red Team labels enter **exclusively** into `StreamingPartitionEvaluator`, which outputs `Recall@K` and `MRR` on Validation (with D4 Test quarantined/unevaluated and PR-AUC/FPR prohibited).

```mermaid
flowchart TD
    subgraph Raw_Telemetry["Raw Telemetry Sources"]
        AUTH["Authentication Logs (auth - Active Pipeline)"]
        FLOWS["Network Flows / Proc / DNS (Ingestion Validation Only)"]
        REDTEAM["Red Team Ground Truth (Isolated Evaluation Only)"]
    end

    subgraph Ingestion_Layer["Ingestion & Canonical Tier"]
        INGEST["Chunked Stream Ingestion (ingestion/lanl/)"]
        NORM["Canonical Schemas (AuthEvent, EntityRef)"]
    end

    subgraph Feature_Graph_Layer["Representation Engineering Tier (Auth Only)"]
        BEHAV_FEAT["35D Auth Behavioral Features (features/)"]
        GRAPH_BUILD["A10 USER/HOST Temporal CSR Graph (graph/)"]
    end

    subgraph Model_Layer["Modeling & Inference Tier"]
        BASE_MODELS["Baselines (FirstSeenEdge / IF / OC-SVM)"]
        GNN_MODELS["A10 GNNs (HeteroGraphSAGE / HeteroGAT, paused Ep2)"]
        INFER["Causal Inference Engine (detection/inference.py)"]
        FUSION["fusion/__init__.py (Deferred Multimodal Stub - Inactive)"]
    end

    subgraph Analyst_Layer["Explainability, Chains & Interfaces (Phases 7.1-7.4)"]
        EXPLAIN["Causal Subgraphs, GAT Attention & Candidate MITRE"]
        CHAIN["Correlative Candidate Chains (Not Confirmed LM)"]
        CLI["7-Command CLI (src/graphsentinel/cli.py)"]
        DASH["Read-Only Localhost Dashboard (dashboard/)"]
    end

    subgraph Eval_Layer["Evaluation Pipeline (Isolated)"]
        EVAL["StreamingPartitionEvaluator (Validation Executed; Test Untouched)"]
        METRICS["Daily Recall@K (50..1000) & Global MRR (No PR-AUC / FPR / Latency)"]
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
    BASE_MODELS -.->|Deferred| FUSION
    GNN_MODELS -.->|Deferred| FUSION
```
