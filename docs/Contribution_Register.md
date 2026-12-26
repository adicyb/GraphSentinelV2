# Contribution Register

**Project Title**: GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks  
**Status**: Synchronized (Final Research Scope & Three Approved Contributions Aligned)  
**Purpose**: Document the approved Research Question and Three Core Contributions alongside verified D4 Validation evidence, explicit evaluation limitations, and historical Phase 0–3 prospective traceability (`N1–N6`, `H1–H4`).

---

## 1. Research Question & Scope Boundaries

**Final Approved Research Question:**
> *Can temporal heterogeneous graph learning improve the identification and ranking of suspicious authentication activity in enterprise networks, while supporting the reconstruction and analysis of potential lateral-movement attack chains?*

> [!IMPORTANT]
> **Mandatory Scope & Limitations Notice**:
> - **Authentication-only evaluated models:** Implemented baselines and A10 GNNs evaluate **authentication (`auth`) telemetry only** (`LogOn` rows for GNNs; scoped `auth` orientations for baselines). **Network-flow (`flows`) and process (`proc`) fusion are deferred and not implemented; `dns` is not part of evaluated models.**
> - **Validation & Holdout Status:** GNN training is **paused after GATv2 Epoch 2**. Checkpoint selection used **Validation Red Team labels (`266` matched positives)** via `recall_at_100`. **No GNN Test-partition evaluation (`[1036800, 1296000)`) has been performed.**
> - **Modest recall & chain limits:** Absolute Validation recall remains modest and unmatched authentication rows are never assumed benign negatives. Reconstructed attack chains are **`correlative_candidate_only`** (`is_confirmed_lateral_movement=false`), and **no experimentally validated multi-hop attack-chain detection accuracy, early-detection performance, or multimodal fusion results exist.**

---

## 2. Final Approved Core Contributions

| # | Approved Contribution | Implemented Components | Observed Status & Evaluation Limitations |
|---:|---|---|---|
| **1** | **Causal temporal heterogeneous graph learning using GraphSAGE and GATv2.** | A10 `USER`/`HOST` graph (`R1`, `R2`, `R3` and explicit reverses `R1_rev`, `R2_rev`, `R3_rev`), Train-fitted `EdgeFeatureStandardizer`, deterministic causal CSR `HeteroNeighborSampler` (`last_seen < t`), score-before-update training/inference, `HeteroGraphSAGE`, `HeteroGAT` (`GATv2Conv`), and `TripartiteEventScoringHead`. | **Implemented & trained on D4 Train (`[0, 691200)`) through GraphSAGE Ep1 and GATv2 Ep2.** Authentication `LogOn` only; flows/process fusion deferred; further training paused; D4 Test (`[1036800, 1296000)`) unevaluated. |
| **2** | **Event-level anomaly ranking using graph-based detection and behavioural baselines.** | Streaming `StreamingPartitionEvaluator` with deterministic `SortKey6` tie-breaking, D4 daily `Recall@K` (`50, 100, 500, 1000`) and global `MRR`, classical baselines (`FirstSeenEdge`, `IsolationForest`, `OneClassSVM` on `20,000`-row Train subsample), `TemporalInferenceEngine`, and daily `TopKAlertBuffer`. | **Evaluated strictly on D4 Validation (`27,936,638` `LogOn` rows, `266` matched positives).** Baselines achieved `0/266` at `R@50..1000` (`MRR <= 0.000147`); `GraphSAGE Ep1` reached `R@100=0.0113`, `R@1000=0.1654`, `MRR=0.000415`; `GATv2 Ep1` reached `R@1000=0.2256`, `MRR=0.000582`; `GATv2 Ep2` reached `R@50=0.0075`, `R@100=0.0188`, `R@500=0.1353`, `R@1000=0.1729`, `MRR=0.000725`. Absolute recall remains modest; zero GNN Test evaluation; PR-AUC/FPR prohibited without negative labels. |
| **3** | **Temporal attack-chain reconstruction and analyst-facing explanations, with clearly stated evaluation limitations.** | Offline `graphsentinel` 7-command CLI, pre-update `CausalSubgraphExtractor`, non-causal `GATAttentionExtractor` (`score_invariance_verified` separate from `recomputed_score_parity_status="not_verified"`), replay coverage indicators (`coverage_verified` / `coverage_assumed` / `coverage_incomplete`), conservative low-confidence ATT&CK mapping (`T1078`, `T1021`), `AttackChainReconstructor` (`correlative_candidate_only`), read-only local SOC dashboard, and synthetic pre-Test demonstration banner. | **Implemented & verified via automated regression suite (`619 passed, 1 skipped` in Ph 9.5 M3).** Attack chains do **not** establish confirmed lateral movement, and **no experimentally validated multi-hop detection accuracy or early-detection latency benchmark exists** (`0` ground-truth chains $\ge 2$ hops in LANL Red Team data). |

---

## 3. Historical Phase 0–3 Traceability Mapping *(Preserved Context)*

*(Preserves original Phase 0–3 prospective claim IDs `N1–N6` and hypotheses `H1–H4` alongside realized outcomes.)*

| ID | Prospective Phase 0–3 Claim | Mapping to Realized & Deferred Scope | Status |
| :--- | :--- | :--- | :--- |
| **N1** | **Authentication & Multimodal Ingestion Foundation** | `auth`/`flows`/`proc`/`dns` chunked validation implemented (`scripts/validate_data.py`); downstream A10 graph consumes `auth` (`LogOn`) only (Contribution 1); `flows`/`proc` modeling deferred. | **Partial (`auth`-only Graph Implemented; Multimodal Deferred)** |
| **N2** | **Hybrid Multimodal Evidence Fusion** | `src/graphsentinel/fusion/__init__.py` remains a placeholder stub. No multimodal or process fusion model has been implemented or benchmarked. | **Deferred (Not Implemented)** |
| **N3** | **Controlled Behavioral vs. Relational Validation Comparison** | Realized on D4 Validation as Contribution 2 (`MRR` and `Recall@K` comparisons above). Training paused after Ep2; Test unevaluated; modest Validation recall. | **Evaluated on D4 Val Only (Paused / Modest Recall / Test Unevaluated)** |
| **N4** | **Early-Detection Latency & Fan-Out Evaluation** | Hop-index metric dropped (`Decision D2`: `0` chains $\ge 2$ hops). Episode latency and fan-out breadth remain **deferred / uncomputed**. | **Deferred (Hop Index Dropped)** |
| **N5** | **Systematic Modality Ablations** | Authentication-only benchmarks executed; `flows` and `proc` feature/graph pipelines and cross-modality ablations are **not implemented**. | **Deferred (`auth`-Only Executed)** |
| **N6** | **Reproducible, Leak-Free Pipeline & Analyst Tooling** | Realized as Contribution 3 (Phase 7.1–7.4 CLI, causal explainability, candidate chains, read-only dashboard, reproducibility runbook, and `artifact_bundle.py`). | **Implemented (Verified via Tests)** |

### Original Phase 0–3 Hypotheses (`H1–H4`) Status
- **H1 (Relational Evidence on Authentication Telemetry):** *Partially supported on D4 Validation, with caveats.* Temporal A10 `HeteroGraphSAGE` and `HeteroGAT` ranked more known Validation positives within daily top-K budgets than tabular/heuristic `auth` baselines (`0/266` for `FirstSeenEdge`/`IF`/`OC-SVM` vs up to `60/266` at `R@1000` for `GATv2 Ep1`), but absolute recall remains modest and **GNN Test holdout generalizability is unverified**.
- **H2 (Multimodal Value):** **Untested / Deferred** (`flows`/`proc` fusion not implemented).
- **H3 (Temporal Early Detection):** **Untested / Deferred** (episode latency and fan-out breadth not measured; hop index dropped).
- **H4 (Hybrid Complementarity):** **Untested / Deferred** (late fusion unimplemented; PR-AUC prohibited without verified negative labels).
