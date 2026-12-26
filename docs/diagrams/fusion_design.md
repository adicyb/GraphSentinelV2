# Fusion Engine Design Diagram *(Deferred / Not Implemented)*

This diagram presents the **deferred theoretical design** of GraphSentinel's multimodal evidence fusion engine (`src/graphsentinel/fusion/__init__.py` remains an unimplemented stub; evaluated GraphSentinel models use authentication telemetry only), combining behavioral anomaly scores, relational graph link prediction scores, and temporal anomaly sequence scores into a unified hybrid score: $S_{hybrid} = f(S_{behavior}, S_{graph}, S_{temporal})$.

> [!NOTE]
> **Deferred Design, Not Implemented or Validated**: This architecture represents an unimplemented historical research design specification and does not describe any active pipeline or empirically validated detection performance claim.

```mermaid
flowchart TD
    subgraph Inputs["Modality Anomaly Scores (Design, not a validated detector)"]
        S_BEH["Behavioral Anomaly Score (S_behavior)"]
        S_GRP["Relational Graph Link Score (S_graph)"]
        S_TMP["Temporal Sequence Score (S_temporal)"]
        M_IND["Missing-Modality Mask Vector [m_auth, m_flow, m_proc]"]
    end

    subgraph Normalization["Score Calibration & Scaling"]
        NORM_BEH["Validation Scaler / Sigmoid Normalization"]
        NORM_GRP["Validation Scaler / Sigmoid Normalization"]
        NORM_TMP["Validation Scaler / Sigmoid Normalization"]
    end

    subgraph Weighting["Masked Late Fusion"]
        APPLY_MASK["Dynamic Weight Re-normalization based on Mask"]
        COMBINE["Weighted Combination: S_hybrid = w_b*S_b + w_g*S_g + w_t*S_t"]
    end

    subgraph Decision["Thresholding & Alert Dispatch"]
        THRESH["Validation-Fitted Threshold (tau_val)"]
        ALERT["Security Alert / Attack Chain Input"]
    end

    S_BEH --> NORM_BEH
    S_GRP --> NORM_GRP
    S_TMP --> NORM_TMP

    NORM_BEH --> APPLY_MASK
    NORM_GRP --> APPLY_MASK
    NORM_TMP --> APPLY_MASK
    M_IND --> APPLY_MASK

    APPLY_MASK --> COMBINE
    COMBINE --> THRESH
    THRESH --> ALERT
```
