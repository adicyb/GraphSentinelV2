# Evaluation Protocol Flow Diagram

This diagram visualizes the leak-free chronological evaluation protocol. Telemetry is ordered by time and partitioned into three contiguous blocks: Train, Validation, and Test. Preprocessing scalers and encoders are fit strictly on the Train split. Decision thresholds and score calibration parameters are tuned exclusively on the Validation split. The Test split is evaluated in a single pass without lookahead or post-hoc threshold adjustment.

```mermaid
flowchart LR
    subgraph Timeline["Chronological Telemetry Stream (T_0 -> T_max)"]
        direction LR
        P_TRAIN["Train Partition (T_0 to T_1)"]
        P_VAL["Validation Partition (T_1 to T_2)"]
        P_TEST["Test Partition (T_2 to T_max)"]
    end

    subgraph Train_Stage["Training Phase"]
        FIT_PRE["Fit Preprocessing & Scalers"]
        FIT_MODEL["Fit Baseline & GNN Models"]
    end

    subgraph Val_Stage["Validation Phase"]
        APPLY_VAL["Transform Val with Train Preprocessors"]
        INFER_VAL["Compute Model Val Scores"]
        CALIB["Fit Score Calibration & Decision Thresholds"]
    end

    subgraph Test_Stage["Testing Phase"]
        APPLY_TEST["Transform Test with Train Preprocessors"]
        INFER_TEST["Compute Model Test Scores"]
        EVAL_METRICS["Single Test Evaluation (PR-AUC, Latency, Ablations)"]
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
