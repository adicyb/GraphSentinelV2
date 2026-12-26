# Evaluation Protocol Flow Diagram

This diagram visualizes the leak-free D4 chronological evaluation protocol as realized in GraphSentinel. Authentication telemetry is ordered by dataset-relative timestamp and partitioned into three half-open blocks: Train (`[0, 691200)` s), Validation (`[691200, 1036800)` s), and Test (`[1036800, 1296000)` s). Fitted baseline scalers and `EdgeFeatureStandardizer` parameters are frozen exclusively on Train. Validation scores compute daily `Recall@K` (`K in {50, 100, 500, 1000}`) and global ranking (`MRR`, `mean_rank`, `median_rank`), with checkpoint selection performed on Validation `recall_at_100`. The Test partition remains quarantined/unevaluated (and blocked in runtime CLI/dashboard tools).

```mermaid
flowchart LR
    subgraph Timeline["D4 Chronological Telemetry Stream (Days 0-14)"]
        direction LR
        P_TRAIN["Train Partition [0, 691200) s"]
        P_VAL["Validation Partition [691200, 1036800) s"]
        P_TEST["Test Partition [1036800, 1296000) s (Quarantined)"]
    end

    subgraph Train_Stage["Training Phase (Auth Only)"]
        FIT_PRE["Fit Baseline Scalers & EdgeFeatureStandardizer"]
        FIT_MODEL["Fit Baselines & A10 GNNs (Paused after GATv2 Ep2)"]
    end

    subgraph Val_Stage["Validation Phase (Executed)"]
        APPLY_VAL["Transform with Frozen Train Statistics"]
        INFER_VAL["Score LogOn Candidates Pre-Update (G_<t)"]
        SELECT["Evaluate Daily Recall@K & MRR; Select Best on recall_at_100"]
    end

    subgraph Test_Stage["Testing Phase (Not Evaluated / CLI Blocked)"]
        APPLY_TEST["Transform Test with Frozen Train Statistics"]
        INFER_TEST["Compute Single-Pass Holdout Test Scores"]
        EVAL_METRICS["Single Test Evaluation (Recall@K & MRR - Pending; No PR-AUC / Latency)"]
    end

    P_TRAIN --> FIT_PRE
    FIT_PRE --> FIT_MODEL

    P_VAL --> APPLY_VAL
    FIT_PRE -.->|Frozen Statistics| APPLY_VAL
    APPLY_VAL --> INFER_VAL
    FIT_MODEL -.->|Frozen Weights| INFER_VAL
    INFER_VAL --> SELECT

    P_TEST --> APPLY_TEST
    FIT_PRE -.->|Frozen Statistics| APPLY_TEST
    APPLY_TEST --> INFER_TEST
    FIT_MODEL -.->|Frozen Weights| INFER_TEST
    SELECT -.->|Fixed Daily Budgets K| EVAL_METRICS
    INFER_TEST --> EVAL_METRICS
```
