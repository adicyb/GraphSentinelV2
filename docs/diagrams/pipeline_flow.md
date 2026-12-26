# End-to-End Pipeline Workflow

This diagram outlines GraphSentinel's implemented authentication-only workflow from raw telemetry ingestion through offline inference, conservative explainability, correlative attack chains, and the read-only local dashboard, while marking deferred multimodal fusion and unevaluated Test evaluation explicitly.

```mermaid
flowchart TD
    S01["Step 1: Streaming Telemetry Ingestion (auth active; flows/proc/dns validation-only)"]
    S02["Step 2: Schema & Monotonicity Validation (scripts/validate_data.py)"]
    S03["Step 3: Canonical Event Normalization (AuthEvent, string ports, relative time)"]
    S04["Step 4: Frozen D4 Chronological Split (Train [0,691200) / Val [691200,1036800) / Test [1036800,1296000))"]
    S05["Step 5: Representation (35D Auth Baselines & A10 USER/HOST Temporal CSR Graph + EdgeFeatureStandardizer)"]
    S06["Step 6: Classical Auth Baselines (FirstSeenEdge / Isolation Forest / One-Class SVM 20k on Train)"]
    S07["Step 7: Relational GNN Training (HeteroGraphSAGE / HeteroGAT on Train LogOn; paused at GATv2 Ep2)"]
    S08["Step 8: Validation Evaluation (Recall@K 50..1000 & MRR; checkpoint selection via recall_at_100; Fusion Deferred)"]
    S09["Step 9: Offline Causal Inference, Explainability & Correlative Candidate Chains (Phases 7.1-7.3)"]
    S10["Step 10: 7-Command CLI & Read-Only Local Analyst Dashboard (Phase 7.2 / 7.4; Test Partition Unevaluated)"]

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
