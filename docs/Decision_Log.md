# Architectural and Methodological Decision Log

**Status**: DRAFT v0.2 (Incorporating Verified Empirical Join Facts and Proposed Evaluation Decisions)  
**Purpose**: Record foundational design decisions, established architectural commitments (A1–A9, E1–E3), proposed methodological decisions (D1–D4, L1, C1), and open research items (B1–B9, O1–O4) guiding GraphSentinel development.

---

## 1. Established Architectural Decisions (A1–A9, E1–E4)

| ID | Decision | Core Rationale | Status | Date |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | Focus strictly on enterprise lateral movement via an offline research prototype. | Lateral movement represents a high-impact, subtle intrusion phase; building an offline prototype permits rigorous scientific validation before tackling production streaming infrastructure. | Established | 2026-10-29 |
| **A2** | Utilize the LANL cybersecurity dataset as primary benchmark, treating DARPA OpTC as an optional secondary extension. | LANL provides extensive enterprise multi-source telemetry with documented Red Team lateral traversal; prioritizing LANL ensures focused execution without scope dilution. | Established | 2026-10-29 |
| **A3** | Ingest three core telemetry modalities: authentication logs (`auth`), network flows (`flows`), and process events (`proc`). | Provides the necessary multimodal signals (credentials, transport connections, endpoint executions) required to detect lateral movement. | Established | 2026-10-29 |
| **A4** | Treat Red Team annotations as sparse partial ground truth for evaluation only; treat unlabeled events as unknown (not benign). | Red Team compromises mark known attacks, but benign activity is unverified; using ground truth for training or assuming unlabeled events are clean introduces severe bias. | Established | 2026-10-29 |
| **A5** | Enforce dataset-relative timestamps, preserve ports as strings, retain flow Start/End durations, and stream via chunked readers. | Standardizes data ingestion without Unix epoch distortions, prevents string port truncation, captures temporal duration, and safeguards host memory. | Established | 2026-10-29 |
| **A6** | Adopt Isolation Forest and One-Class SVM as baselines, GraphSAGE and GAT as graph models; treat hybrid fusion superiority as an empirical hypothesis. | Balances well-understood tabular anomaly detectors with state-of-the-art inductive GNNs; scientific integrity demands testing rather than assuming fusion superiority. | Established | 2026-10-29 |
| **A7** | Enforce strictly chronological splits, fit preprocessors on train only, and tune calibration and thresholds exclusively on validation. | Prevents temporal lookahead leakage, ensuring test set metrics accurately reflect genuine operational performance. | Established | 2026-10-29 |
| **A8** | Test research hypotheses empirically; make no claims of novelty without prior exhaustive literature review. | Ensures adherence to rigorous academic research ethics and transparent experimental verification. | Established | 2026-10-29 |
| **A9** | Treat CLI replay and visualization dashboard strictly as consumer interfaces; non-core tooling must never block pipeline completion. | Guarantees that analytical core development (ingestion, features, models, evaluation) remains the paramount engineering priority (Tier 1). | Established | 2026-10-29 |
| **E1** | Project Python is 3.12 in a uv-managed .venv; system Python 3.14 untouched. | Widest compatibility for the PyTorch/PyG ecosystem. | Established | 2026-10-29 |
| **E2** | PyTorch from default PyPI CUDA wheel (v2.15.0+cu132), PyG core only (v2.8.1); sampling extensions deferred until needed. | Standard PyPI CUDA build provides seamless GPU support for RTX 3050 without custom wheel indexes; C++ sampling extensions deferred until mini-batch requirements emerge. | Established | 2026-10-29 |
| **E3** | Code must be device-agnostic (cpu/cuda from config); the GPU is an optimization, not a requirement. | Ensures code executes seamlessly across developer environments with or without dedicated GPUs, guaranteeing portability and robustness. | Established | 2026-10-29 |
| **E4** | Repository hygiene rules SR1-SR5 are mandatory. | Protects repository against leakage of personal identifiers, credentials, and non-reproducible local artifacts prior to public dissemination. | Established | 2026-10-31 |

---

## 2. Proposed Methodological Decisions (D1–D4, L1, C1)

All decisions in this section are marked **Proposed** pending empirical validation across downstream pipeline phases.

| ID | Decision Topic | Decision Summary | Core Rationale | Status | Evidence Document | Date |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| D1 | Primary Evaluation Unit | Individual authentication event `(source_user, source_computer, destination_computer, timestamp)` serves as the primary detection target. | Matches ground truth Red Team compromise tuples directly and exhibits a clean 1-to-1 correspondence in 700 of 701 matched keys (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py | 2026-10-30 |
| D2 | Early-Detection Metrics | Drop hop-index metric; evaluate early detection via detection latency per episode and fan-out breadth at initial alarm. | Zero multi-hop chains of depth $\ge 2$ exist across all time gaps tested; Red Team compromises manifest as star-like one-hop fan-outs (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/inspect_redteam.py | 2026-10-30 |
| D3 | Multimodal Evaluation Window | Constrain multimodal evaluation window to Days 0–14 (times $t \in [0, 1{,}296{,}000]$ s); days 15+ are identity+endpoint only and non-comparable. | Network flows are dense only in Days 0–14 (92.29% of all flows); Days 15+ lack comparable network flow telemetry (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | `artifacts/validation_full/flows_validation_report.json`, `docs/Dataset_Provenance.md` | 2026-10-30 |
| D4 | Chronological Split Boundaries | Define chronological split boundaries conditioned on weekly activity cycles and Day 8/12 label bursts [TBD]. | Red Team labels concentrate heavily in Day 8 (273 keys) and Day 12 (209 keys), while auth and proc volume follows 7-day cyclical workweek patterns. | Proposed | local report (not tracked); regenerate with scripts/inspect_redteam.py, `artifacts/validation_full/auth_validation_report.json` | 2026-10-30 |
| L1 | Label Rule Definition | An auth row is positive iff it matches a unique Red Team key on exact time, user (src_user), src_computer, and dst_computer at tolerance 0. | 701 of 715 unique keys match at tolerance 0 with only 4 rows ambiguity; wider tolerances yield zero additional unique keys (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py | 2026-10-30 |
| C1 | Candidate Evaluation Sets | Evaluate performance across two candidate pools: all authentication rows and `LogOn`-only rows; NTLM filtering is strictly prohibited. | Domain logic dictates lateral movement manifests as remote host logons; NTLM filtering acts as an artificial shortcut/label leak (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py, `docs/Evaluation_Protocol.md` | 2026-10-30 |
| B1 | Primary Graph Objective | Primary graph objective: edge-level link prediction over logon edges (GraphSAGE encoder; GAT with the same decoder); mandatory baselines first-seen-edge and Isolation Forest; training details frozen after candidate analysis. | Mandatory baselines and inductive graph formulation (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | `docs/Decision_Log.md` | 2026-10-30 |

---

## 3. Open Methodological Decisions and Open Items (B1–B9, O1–O4)

| ID | Decision Topic | Discussion & Candidate Options | Status | Target Resolution | Evidence Document |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | **GNN Learning Objective** | Primary graph objective: edge-level link prediction over logon edges (GraphSAGE encoder; GAT with the same decoder); mandatory baselines first-seen-edge and Isolation Forest; training details frozen after candidate analysis. | Established | Phase 3 | `docs/Decision_Log.md` |
| **B2** | **Secondary Evaluation Units** | Secondary evaluation on rolling user-window aggregates vs. host-pair session windows. | Open [TBD] | Phase 3 | `docs/Evaluation_Protocol.md` |
| **B3** | **Multimodal Window Edge Cutoff** | Exact cutoff mechanics for day 14 boundary handling in streaming window buffers. | Open [TBD] | Phase 3 | `docs/Dataset_Provenance.md` |
| **B4** | **Exact Split Timestamps** | Exact numerical timestamps ($T_1, T_2$) partitioning Days 0–14 into train, validation, and test splits. | Open [TBD] | Phase 3 | local report (not tracked); regenerate with scripts/inspect_redteam.py |
| **B5** | **Missing-Modality Handling Strategy** | Dynamic weight re-normalization with explicit binary mask vector vs. learned modality dropout during training. | Open [TBD] | Phase 6 | Model Architecture |
| **B6** | **Fusion Formulation & Calibration** | Calibrated linear combination vs. logistic meta-classifier vs. rank averaging; tuning threshold by max F1 on validation. | Open [TBD] | Phase 8 | Model Architecture |
| **B7** | **Episode Definition for Latency** | Heuristic rules defining discrete Red Team intrusion episode boundaries for detection latency and fan-out breadth measurement. | Open [TBD] | Phase 3 / Phase 9 | local report (not tracked); regenerate with scripts/inspect_redteam.py |
| **B8** | **False-Positive Reporting Methodology** | Categorizing high-scoring unlabeled events: manual heuristic rules vs. administrative cluster sampling vs. reporting unmatched alarms separately. | Open [TBD] | Phase 9 | `docs/Evaluation_Protocol.md` |
| **B9** | **Heterogeneous vs. Homogeneous Graph Start** | Beginning graph implementation with a bipartite User-Host projection before expanding, or constructing full heterogeneous graph from day one. | Open [TBD] | Phase 5 | Graph Construction |
| **O1** | **PyG Neighbor-Sampling Backend** | PyG neighbor-sampling backend (pyg-lib or torch-sparse) is not installed; LinkNeighborLoader/NeighborLoader unavailable. Options: full-batch windowed training, install a backend if wheels exist for torch 2.15 + cu132, or custom sampler. Decide in Phase 5 after measuring real graph sizes. | Open | Phase 5 | Environment Smoke Test |
| O2 | **Unmatched Red Team Keys** | 14 Red Team keys match no auth row; cause unknown. | Open | Phase 3 | local report (not tracked); regenerate with scripts/join_redteam_auth.py |
| O3 | **Process Volume Spikes** | proc volume roughly doubles on day index 14 and 50; cause unknown; day 14 is the last day of the multimodal window. | Open | Phase 3 | `artifacts/validation_full/proc_validation_report.json` |
| O4 | **Model Shortcut Risks** | shortcut risk: positives are uniformly NTLM/Network/LogOn and 95.5% of labels come from one source host (`C17693`). | Open | Phase 4 / Phase 8 | local report (not tracked); regenerate with scripts/join_redteam_auth.py, scripts/inspect_redteam.py |
