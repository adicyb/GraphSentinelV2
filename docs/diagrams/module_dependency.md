# Module Dependency Hierarchy Diagram

This diagram specifies the strictly allowed dependency directions across the realized GraphSentinel codebase (`src/graphsentinel/`). Note that `fusion` (`src/graphsentinel/fusion/__init__.py`) remains a deferred placeholder stub unused by `attack_chain`, `evaluation`, `cli`, or `dashboard`.

```mermaid
flowchart TD
    UTILS["utils (Chronological guards & software provenance)"]
    SCHEMA["schema (Canonical entities, AuthEvent, SplitPartition)"]
    INGEST["ingestion (Chunked LANL auth/flows/proc/dns readers)"]
    FEAT["features (35D auth baselines & EdgeFeatureStandardizer)"]
    GRAPH["graph (A10 USER/HOST CSR tracker & causal sampler)"]
    MODELS["models (Baselines, HeteroGraphSAGE, HeteroGAT, scoring head)"]
    TRAINING["training (Engine, checkpoints, D4 shards, validator)"]
    DETECTION["detection (TemporalInferenceEngine & TopKAlertBuffer)"]
    FUSION["fusion (Deferred multimodal stub - unused)"]
    CHAIN["attack_chain (Correlative candidate chains only)"]
    EXPLAIN["explainability (Causal subgraph, GAT attention, conservative MITRE)"]
    EVAL["evaluation (Recall@K & MRR; Red Team isolated)"]
    CLI["cli & scripts (7-command CLI & training/bundle helpers)"]
    DASH["dashboard (Read-only local SOC dashboard)"]

    %% Implemented dependency hierarchy
    INGEST --> SCHEMA
    FEAT --> SCHEMA
    GRAPH --> SCHEMA
    GRAPH --> UTILS

    MODELS --> GRAPH
    MODELS --> FEAT

    TRAINING --> MODELS
    TRAINING --> GRAPH
    TRAINING --> FEAT
    TRAINING --> EVAL
    TRAINING --> UTILS

    DETECTION --> MODELS
    DETECTION --> GRAPH
    DETECTION --> TRAINING
    DETECTION --> SCHEMA
    DETECTION --> UTILS

    EVAL --> SCHEMA
    EVAL --> UTILS

    CHAIN --> DETECTION
    EXPLAIN --> DETECTION
    EXPLAIN --> CHAIN
    EXPLAIN --> GRAPH

    CLI --> DETECTION
    CLI --> EXPLAIN
    CLI --> DASH
    CLI --> UTILS

    DASH --> DETECTION
    DASH --> EXPLAIN
    DASH --> CHAIN
    DASH --> UTILS
```
