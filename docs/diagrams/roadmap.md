# Phased Implementation Roadmap

This diagram illustrates the chronological progression of GraphSentinel development across Phases 0 through 10. Each phase is separated by an explicit gate criterion that must be validated prior to initiating subsequent work. Note that this roadmap is structured around engineering milestones and phase gates; no calendar dates are asserted as commitments.

```mermaid
flowchart TD
    P00["Phase 0: Environment Audit & Toolchain Verification"]
    G00{"Gate 0: PyTorch, PyG, CUDA & RAM constraints verified"}

    P01["Phase 1: Foundation & Repository Structure"]
    G01{"Gate 1: Schema definitions, base classes & structure tests pass"}

    P02["Phase 2: Ingestion & Telemetry Validation"]
    G02{"Gate 2: Streaming parsers validated against sample datasets"}

    P03["Phase 3: Red Team Inspection & Protocol Freeze"]
    G03{"Gate 3: Evaluation ground truth isolated & split points frozen"}

    P04["Phase 4: Behavioral Profiling & Baseline Models"]
    G04{"Gate 4: Isolation Forest & One-Class SVM trained on train split"}

    P05["Phase 5: Graph Representation & GraphSAGE Link Prediction"]
    G05{"Gate 5: GraphSAGE mini-batch link prediction working on auth graph"}

    P06["Phase 6: Multimodal Window Alignment (Proc & Flows)"]
    G06{"Gate 6: Temporal co-occurrence alignment across modalities verified"}

    P07["Phase 7: GAT, OC-SVM & Single-Modality Ablations"]
    G07{"Gate 7: Relational models and baseline ablations fully benchmarked"}

    P08["Phase 8: Multimodal Evidence Fusion & Temporal Chains"]
    G08{"Gate 8: Late-fusion engine & multi-hop correlation functional"}

    P09["Phase 9: Early-Detection Metrics & Error Analysis"]
    G09{"Gate 9: Hop-index feasibility resolved & detection latency computed"}

    P10["Phase 10: CLI Replay, Analyst Dashboard & Final Report"]
    G10{"Gate 10: End-to-end replay verified & technical documentation complete"}

    P00 --> G00
    G00 --> P01
    P01 --> G01
    G01 --> P02
    P02 --> G02
    G02 --> P03
    P03 --> G03
    G03 --> P04
    P04 --> G04
    G04 --> P05
    P05 --> G05
    G05 --> P06
    P06 --> G06
    G06 --> P07
    P07 --> G07
    G07 --> P08
    P08 --> G08
    G08 --> P09
    P09 --> G09
    G09 --> P10
    P10 --> G10
```
