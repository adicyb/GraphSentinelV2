# Phased Implementation Roadmap *(Historical Plan + Realized Outcomes)*

This diagram preserves GraphSentinel's initial Phase 0–10 milestone plan alongside its **realized execution status** (matching `docs/Phases.md` and `docs/Architecture.md` §3.8): authentication baselines, A10 GNN Validation (`GraphSAGE` Ep1, `GATv2` Ep1–Ep2), and Phase 7.1–7.4 inference/CLI/explainability/dashboard tooling are implemented, while multimodal fusion, hop-index evaluation, early-detection latency benchmarks, and GNN Test evaluation remain deferred or unperformed.

```mermaid
flowchart TD
    P00["Phase 0: Environment Audit & Toolchain Verification"]
    G00{"Gate 0: Completed (PyTorch, PyG, CUDA & uv env verified)"}

    P01["Phase 1: Foundation & Repository Structure"]
    G01{"Gate 1: Completed (Canonical AuthEvent & schema tests)"}

    P02["Phase 2: Ingestion & Telemetry Validation"]
    G02{"Gate 2: Completed (Streaming auth/flows/proc/dns parsers validated)"}

    P03["Phase 3: Red Team Inspection & Protocol Freeze"]
    G03{"Gate 3: Completed (Labels isolated in evaluation/; D4 splits frozen)"}

    P04["Phase 4: Behavioral Profiling & Baseline Models"]
    G04{"Gate 4: Completed on D4 Val (FirstSeenEdge, IF, OC-SVM)"}

    P05["Phase 5: Graph Representation & GraphSAGE / GATv2 (Auth Only)"]
    G05{"Gate 5: Completed on D4 Val (A10 GNNs trained; paused after GATv2 Ep2; Test unrun)"}

    P06["Phase 6 (Original Design): Multimodal Window Alignment (Proc & Flows)"]
    G06{"Gate 6: Deferred (flows/proc stop after ingestion validation)"}

    P07["Phase 7 (Original Design): GAT & Multimodal Ablations"]
    G07{"Gate 7: Auth GATv2 benchmarked on D4 Val; multimodal ablations deferred"}

    P08["Phase 8 (Original Design): Multimodal Fusion & Attack Chains"]
    G08{"Gate 8: Fusion deferred (stub only); Ph 7.3 candidate chains implemented"}

    P09["Phase 9 (Superseded by D2/D4): Early-Detection Metrics & PR-AUC"]
    G09{"Gate 9: Hop-index dropped; PR-AUC prohibited; latency uncomputed"}

    P10["Phase 10 (Realized in Phases 7.1-7.4 & 9.2-9.6): CLI, Explainability & Dashboard"]
    G10{"Gate 10: Implemented & verified (7-command CLI, causal UI, reproducibility runbook)"}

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
