# End-to-End Pipeline Workflow

This diagram outlines the 10 sequential stages of GraphSentinel's end-to-end experimental and operational pipeline. Each stage is gated by strict data validation and chronological boundaries to prevent temporal data leakage.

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
