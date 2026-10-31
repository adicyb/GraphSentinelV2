# Module Dependency Hierarchy Diagram

This diagram specifies the strictly allowed import and dependency directions across the GraphSentinel codebase. Upstream modules provide foundational definitions and data loaders, while downstream consumer tiers import from upstream components. Cyclic dependencies and reverse dependencies (such as modeling or detection packages importing visualization dashboards) are strictly prohibited.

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
