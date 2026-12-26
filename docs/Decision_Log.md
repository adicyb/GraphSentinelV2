# Architectural and Methodological Decision Log

**Status**: DRAFT v0.4 (Decision D4 Frozen; Architectural Decision A10 Established)  
**Purpose**: Record foundational design decisions, established architectural commitments (A1–A10, E1–E4), established methodological decisions (D1–D4, L1, C1, B1), and open research items (B2–B8, O1–O4) guiding GraphSentinel development. Resolves O5 and B9.

---

## 1. Established Architectural Decisions (A1–A10, E1–E4)

| ID | Decision | Core Rationale | Status | Date |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | Focus strictly on enterprise lateral movement via an offline research prototype. | Lateral movement represents a high-impact, subtle intrusion phase; building an offline prototype permits rigorous scientific validation before tackling production streaming infrastructure. | Established | 2026-10-29 |
| **A2** | Utilize the LANL cybersecurity dataset as primary benchmark, treating DARPA OpTC as an optional secondary extension. | LANL provides extensive enterprise multi-source telemetry with documented Red Team lateral traversal; prioritizing LANL ensures focused execution without scope dilution. | Established | 2026-10-29 |
| **A3** | Ingest three core telemetry modalities: authentication logs (`auth`), network flows (`flows`), and process events (`proc`). | Provides the necessary multimodal signals (credentials, transport connections, endpoint executions) required to detect lateral movement. | Established | 2026-10-29 |
| **A4** | Treat Red Team annotations as sparse partial ground truth for evaluation only; treat unlabeled events as unknown (not benign). | Red Team compromises mark known attacks, but benign activity is unverified; using ground truth for training or assuming unlabeled events are clean introduces severe bias. | Established | 2026-10-29 |
| **A5** | Enforce dataset-relative timestamps, preserve ports as strings, retain flow Start/End durations, and stream via chunked readers. | Standardizes data ingestion without Unix epoch distortions, prevents string port truncation, captures temporal duration, and safeguards host memory. | Established | 2026-10-29 |
| **A6** | Adopt Isolation Forest and One-Class SVM as baselines, GraphSAGE and GAT as graph models; treat hybrid fusion superiority as an empirical hypothesis. | Balances well-understood tabular anomaly detectors with state-of-the-art inductive GNNs; scientific integrity demands testing rather than assuming fusion superiority. | Established | 2026-10-29 |
| **A7** | Enforce strictly chronological splits, fit preprocessors on train only, and tune operating points and alert-budget thresholds exclusively on validation. | Prevents temporal lookahead leakage, ensuring test set metrics accurately reflect genuine operational performance. | Established | 2026-10-29 |
| **A8** | Test research hypotheses empirically; make no claims of novelty without prior exhaustive literature review. | Ensures adherence to rigorous academic research ethics and transparent experimental verification. | Established | 2026-10-29 |
| **A9** | Treat CLI replay and visualization dashboard strictly as consumer interfaces; non-core tooling must never block pipeline completion. | Guarantees that analytical core development (ingestion, features, models, evaluation) remains the paramount engineering priority (Tier 1). | Established | 2026-10-29 |
| **A10** | Adopt Heterogeneous Temporal USER/HOST Graph Architecture as primary graph representation. | Full un-sampled B9 diagnostic validation proved pure homogeneous HOST->HOST graph misses credential identity (100% of attacks used USER accounts; 73.9% novel in R1 vs 26.1% in R3 cumulative test). Heterogeneous graph incorporates USER and HOST nodes with typed relations R1, R2, R3, and event-conditioned R1S scoring S(e) = f(h_user, h_src_host, h_dst_host). Resolves O5 and B9. | Established | 2026-11-09 |
| **E1** | Project Python is 3.12 in a uv-managed .venv; system Python 3.14 untouched. | Widest compatibility for the PyTorch/PyG ecosystem. | Established | 2026-10-29 |
| **E2** | PyTorch from default PyPI CUDA wheel (v2.15.0+cu132), PyG core only (v2.8.1); sampling extensions deferred until needed. | Standard PyPI CUDA build provides seamless GPU support for RTX 3050 without custom wheel indexes; C++ sampling extensions deferred until mini-batch requirements emerge. | Established | 2026-10-29 |
| **E3** | Code must be device-agnostic (cpu/cuda from config); the GPU is an optimization, not a requirement. | Ensures code executes seamlessly across developer environments with or without dedicated GPUs, guaranteeing portability and robustness. | Established | 2026-10-29 |
| **E4** | Repository hygiene rules SR1-SR5 are mandatory. | Protects repository against leakage of personal identifiers, credentials, and non-reproducible local artifacts prior to public dissemination. | Established | 2026-10-31 |

---

## 2. Established Methodological Decisions (D1–D4, L1, C1, B1)

Methodological decisions governing evaluation protocol, candidate pools, ground-truth matching, and chronological splitting.

| ID | Decision Topic | Decision Summary | Core Rationale | Status | Evidence Document | Date |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| D1 | Primary Evaluation Unit | Individual authentication event `(source_user, source_computer, destination_computer, timestamp)` serves as the primary detection target. | Matches ground truth Red Team compromise tuples directly and exhibits a clean 1-to-1 correspondence in 700 of 701 matched keys (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py | 2026-10-30 |
| D2 | Early-Detection Metrics | Drop hop-index metric; evaluate early detection via detection latency per episode and fan-out breadth at initial alarm. | Zero multi-hop chains of depth $\ge 2$ exist across all time gaps tested; Red Team compromises manifest as star-like one-hop fan-outs (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/inspect_redteam.py | 2026-10-30 |
| D3 | Multimodal Evaluation Window | Constrain multimodal evaluation window to Days 0–14 (times $t \in [0, 1{,}296{,}000)$ s); days 15+ are identity+endpoint only and non-comparable. | Network flows are dense only in Days 0–14 (92.29% of all flows); Days 15+ lack comparable network flow telemetry (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | `artifacts/validation_full/flows_validation_report.json`, `docs/Dataset_Provenance.md` | 2026-10-30 |
| D4 | Chronological Split Boundaries | Adopt Candidate 3 (burst-preserving split) over Days 0–14: Train `[0, 691200)` (Days 0–7), Val `[691200, 1036800)` (Days 8–11), Test `[1036800, 1296000)` (Days 12–14). | Captures the observed enterprise workday and weekend diurnal pattern across the eight-day baseline (Days 0–7: mid-week, weekend lull, and workweek resumption); preserves Burst 1 in Val (266 pos) for operating-point selection / alert-budget tuning and Burst 2 in Test (307 pos, 76.8% novel dst hosts) for holdout; rejects 60/20/20 (val has only 5 pos, producing highly unstable estimates and insufficient evidence for reliable operating-point selection) and 70/15/15 (arbitrary midday cuts, bakes Day 8 burst into train baseline, starves test to 100 pos); explicitly acknowledged as a label-informed split design; strictly prohibits labels entering model features, training, or graph construction; observes 50 pos in train as low-incidence baseline contamination; keeps test partition untouched until final holdout evaluation. | Established | `artifacts/analysis/candidates.json`, `docs/Evaluation_Protocol.md` | 2026-11-02 |
| L1 | Label Rule Definition | An auth row is positive iff it matches a unique Red Team key on exact time, user (src_user), src_computer, and dst_computer at tolerance 0. | 701 of 715 unique keys match at tolerance 0 with only 4 rows ambiguity; wider tolerances yield zero additional unique keys (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py | 2026-10-30 |
| C1 | Candidate Evaluation Sets | Evaluate performance across two candidate pools: all authentication rows and `LogOn`-only rows; NTLM filtering is strictly prohibited. | Domain logic dictates lateral movement manifests as remote host logons; NTLM filtering acts as an artificial shortcut/label leak (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | local report (not tracked); regenerate with scripts/join_redteam_auth.py, `docs/Evaluation_Protocol.md` | 2026-10-30 |
| B1 | Primary Graph Objective | Primary graph objective: edge-level link prediction over logon edges (GraphSAGE encoder; GAT with the same decoder); mandatory baselines first-seen-edge and Isolation Forest; training details frozen after candidate analysis. | Mandatory baselines and inductive graph formulation (decided by the project architect on 2026-10-30 from Redteam_Auth_Join.md / Redteam_Inspection.md / flows report). | Established | `docs/Decision_Log.md` | 2026-10-30 |

---

## 3. Open Methodological Decisions and Open Items (B2–B8, O1–O4)

| ID | Decision Topic | Discussion & Candidate Options | Status | Target Resolution | Evidence Document |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B2** | **Secondary Evaluation Units** | Secondary evaluation on rolling user-window aggregates vs. host-pair session windows. | Open [TBD] | Phase 3 | `docs/Evaluation_Protocol.md` |
| **B3** | **Multimodal Window Edge Cutoff** | Exact cutoff mechanics for day 14 boundary handling in streaming window buffers. | Open [TBD] | Phase 3 | `docs/Dataset_Provenance.md` |
| **B4** | **Exact Split Timestamps** | Exact numerical timestamps ($T_1 = 691{,}200$s, $T_2 = 1{,}036{,}800$s) partitioning Days 0–14 into train, validation, and test splits. | Resolved (Established in D4) | Phase 3 | `artifacts/analysis/candidates.json`, `docs/Evaluation_Protocol.md` |
| **B5** | **Missing-Modality Handling Strategy** | Dynamic weight re-normalization with explicit binary mask vector vs. learned modality dropout during training. | Open [TBD] | Phase 6 | Model Architecture |
| **B6** | **Fusion Formulation & Score Combination** | Linear score combination vs. logistic meta-classifier vs. rank averaging; supervised probability calibration unsupported due to absence of verified negative labels; tuning score threshold / alert budget on validation. | Open [TBD] | Phase 8 | Model Architecture |
| **B7** | **Episode Definition for Latency** | Heuristic rules defining discrete Red Team intrusion episode boundaries for detection latency and fan-out breadth measurement. | Open [TBD] | Phase 3 / Phase 9 | local report (not tracked); regenerate with scripts/inspect_redteam.py |
| **B8** | **False-Positive Reporting Methodology** | Categorizing high-scoring unlabeled events: manual heuristic rules vs. administrative cluster sampling vs. reporting unmatched alarms separately. | Open [TBD] | Phase 9 | `docs/Evaluation_Protocol.md` |
| **B9** | **Heterogeneous vs. Homogeneous Graph Start** | Beginning graph implementation with a bipartite User-Host projection before expanding, or constructing full heterogeneous graph from day one. | Resolved (Established in A10) | Phase 3 | `artifacts/analysis/b9_diagnostics.json`, `local/reports/b9_diagnostics_report.md` |
| **O1** | **PyG Neighbor-Sampling Backend** | PyG neighbor-sampling backend (pyg-lib or torch-sparse) is not installed; LinkNeighborLoader/NeighborLoader unavailable. Options: full-batch windowed training, install a backend if wheels exist for torch 2.15 + cu132, or custom sampler. Decide in Phase 5 after measuring real graph sizes. | Open | Phase 5 | Environment Smoke Test |
| O2 | **Unmatched Red Team Keys** | 14 Red Team keys match no auth row; cause unknown. | Open | Phase 3 | local report (not tracked); regenerate with scripts/join_redteam_auth.py |
| O3 | **Process Volume Spikes** | proc volume roughly doubles on day index 14 and 50; cause unknown; day 14 is the last day of the multimodal window. | Open | Phase 3 | `artifacts/validation_full/proc_validation_report.json` |
| O4 | **Model Shortcut Risks** | shortcut risk: positives are uniformly NTLM/Network/LogOn and 95.5% of labels come from one source host (`C17693`). | Open | Phase 4 / Phase 8 | local report (not tracked); regenerate with scripts/join_redteam_auth.py, scripts/inspect_redteam.py |
| O5 | **Graph-Semantic Disagreement between Baselines and GNN** | First-Seen-Edge baseline models HOST -> HOST (src_computer -> dst_computer) relationships. Proposed GNN formulated over USER/HOST interactions, while evaluation target is (time, src_user, src_computer, dst_computer). Resolved by A10: First-Seen-Edge retained on HOST -> HOST (R3) as classical baseline; GNN evaluates heterogeneous R1/R2/R3 with event-conditioned R1S scoring S(e) = f(h_user, h_src_host, h_dst_host). | Resolved (Established in A10) | Phase 3 | `artifacts/analysis/b9_diagnostics.json`, `local/reports/b9_diagnostics_report.md` |

---

## 4. Architectural Decision A10 — Heterogeneous Temporal USER/HOST Graph Architecture

**Status**: Established (2026-11-09)  
**Resolves**: O5 (Graph-Semantic Disagreement between Baselines and GNN), B9 (Heterogeneous vs. Homogeneous Graph Start)  
**Evidence Base**: `artifacts/analysis/b9_diagnostics.json`, `local/reports/b9_diagnostics_report.md` (336.7M multimodal events evaluated over Days 0–14).

### 4.1 Node Types
The primary enterprise graph topology defines two canonical node types:
- `USER`: Human and service identity entities extracted from authentication event `src_user` fields.
- `HOST`: Endpoint, server, and infrastructure machine entities extracted from `src_computer` and `dst_computer` fields.

### 4.2 Typed Directed Relations & Message-Passing Directions
The canonical graph topology defines typed directed relations and their explicit reverse message-passing relations:
1. **Forward Relations (Interaction Semantics)**:
   - **$R_1$: `USER` $\xrightarrow{\text{logon\_to}}$ destination `HOST`**: Primary authentication access edge (`(src_user, dst_computer)`).
   - **$R_2$: `USER` $\xrightarrow{\text{originates\_at}}$ source `HOST`**: Authentication origin/workstation binding (`(src_user, src_computer)`).
   - **$R_3$: source `HOST` $\xrightarrow{\text{communicates\_with}}$ destination `HOST`**: Computer-to-computer network authentication (`(src_computer, dst_computer)`).
2. **Explicit Reverse Relations (Message-Passing Invariant)**:
   - Under standard source-to-destination message passing (e.g. PyG `(src, dst)` where `dst` aggregates from `src`), `USER` nodes have zero incoming edges if only forward $R_1, R_2$ exist.
   - Explicit reverse relations are defined to enable relation-aware message passing into `USER` and `HOST` nodes:
     - **$R_{1\text{rev}}$: destination `HOST` $\xrightarrow{\text{logged\_on\_from}}$ `USER`**: Message passing from destination host to accessing user.
     - **$R_{2\text{rev}}$: source `HOST` $\xrightarrow{\text{origin_of}}$ `USER`**: Message passing from origin workstation to initiating user.
     - **$R_{3\text{rev}}$: destination `HOST` $\xrightarrow{\text{received\_from}}$ source `HOST`**: Inbound host-to-host communication context.
3. **Relation Contributions to Node Embeddings**:
   - **$h_{\text{user}}$**: Aggregates incoming messages from destination hosts via $R_{1\text{rev}}$ and from source hosts via $R_{2\text{rev}}$.
   - **$h_{\text{src\_host}}$**: Aggregates incoming messages from users initiating activity via $R_2$ (`USER` $\xrightarrow{\text{originates\_at}}$ `src_host`) and from inbound host peers via $R_{3\text{rev}}$.
   - **$h_{\text{dst\_host}}$**: Aggregates incoming messages from authenticating users via $R_1$ (`USER` $\xrightarrow{\text{logon\_to}}$ `dst_host`) and from source host peers via $R_3$ (`src_host` $\xrightarrow{\text{communicates\_with}}$ `dst_host`).
   - Heterogeneous GNN encoders (`GraphSAGE` and `GAT` via `HeteroConv`) assign separate parameter matrices to each forward and reverse relation type.

### 4.3 Canonical Event-Level Representation & Event-Conditioned Scoring ($R_1S$)
- **Canonical Authentication Event**: The evaluation target preserves the complete 4-tuple:
  $$e = (t, \text{src\_user}, \text{src\_computer}, \text{dst\_computer})$$
- **Event-Conditioned Scoring Context ($R_1S$)**:
  - The event-scoring component jointly evaluates all three participating entities:
    $$S(e) = f\left(h_{\text{user}}, h_{\text{src\_host}}, h_{\text{dst\_host}}\right)$$
  - **Graph Representation Rule**: $R_1S$ must **not** be represented as an ordinary pairwise edge without explicit design justification. The graph preserves typed pairwise relations ($R_1, R_2, R_3$ and their reverses), while event scoring evaluates the hyper-relational triple via the conditioned scoring head.
- **Repeated-Edge Temporal Semantics (Corrected Invariant)**:
  - If a relationship ($R_1, R_2, R_3$) was established by historical events prior to timestamp $t$ ($t' < t$), **that historical edge remains visible in the graph context $G_{<t}$**. Historical edges are **never removed** merely because the current event repeats them.
  - The current occurrence of event $e$ at timestamp $t$ **must not update recurrence counts, last-seen timestamps, interval statistics, or any other graph attribute before its score $S(e)$ is calculated**.
  - Existing historical edges may contribute their historical state (e.g. historical `recurrence_count`, historical `last_seen_time < t`) to the current event's scoring context.
  - After scoring, the graph state is updated in accordance with the atomic timestamp-batch policy.
- **Sampled Unobserved Negative Scoring & Objective**:
  - Training uses **sampled unobserved negatives** (strictly NOT assumed or described as confirmed benign negatives):
    - Candidate universe: $\mathcal{U} \times \mathcal{H} \times \mathcal{H}$.
    - Uniform and degree-aware sampling strategies are evaluated comparatively.
    - Red Team and evaluation labels are strictly quarantined from negative sampling.
  - **Score Direction & Loss Formulation**:
    - Scoring function $S(e)$ produces a compatibility score where higher values denote normal/expected connectivity.
    - Loss is formulated as margin-ranking loss on sampled unobserved negatives:
      $$\mathcal{L} = \max\left(0,\, \gamma - S(e_{\text{pos}}) + S(e_{\text{neg}})\right)$$
    - For operational anomaly detection, the event anomaly score is the negative compatibility: $A(e) = -S(e)$ (or $1 - \sigma(S(e))$), where higher $A(e)$ indicates higher anomalousness.

### 4.4 Model Requirements & Methodological Invariants
1. **Relation-Aware Message Passing**:
   - GNN encoders (GraphSAGE and GAT) employ typed operators across forward ($R_1, R_2, R_3$) and reverse ($R_{1\text{rev}}, R_{2\text{rev}}, R_{3\text{rev}}$) relations.
2. **Exclusion of Account-Class and Identity Shortcuts**:
   - Account class (`USER`, `MACHINE`, `ANONYMOUS`, `OTHER`) and authentication type (`auth_type`, e.g. NTLM) are strictly excluded from node and edge features in the primary model configuration.
   - Quarantined strictly to separate ablation experiments (consistent with Decisions A3, C1, and Open Item O4).
3. **Inductive Cold-Start Handling for Unseen Entities**:
   - Unseen entities (users and hosts) are **never mapped to a single shared unknown node**.
   - Every newly encountered entity receives its own unique, deterministic internal ID via chronological interning upon first observation.
   - Unseen entities receive feature-based initial representations (e.g., zero historical degree, zero historical event volume, neutral activity priors based exclusively on their first-observed event attributes, without access to any future interactions).
4. **Timestamp-Level Causality via Atomic Timestamp Batches**:
   - The primary evaluation and streaming inference protocol enforces atomic timestamp batches:
     1. Construct graph state $G_{<t}$ using only events with timestamps strictly earlier than $t$.
     2. Score every event at timestamp $t$ using the same pre-update graph state $G_{<t}$.
     3. Do not allow events sharing timestamp $t$ to influence one another.
     4. After all events at timestamp $t$ have been scored, update graph state with the entire timestamp batch for timestamp $t$.
     5. Advance to the next timestamp.
   - Minibatch training reproduces this boundary using chronological micro-batches or temporal edge-time masking ($t_{\text{edge}} < t_{\text{event}}$).
5. **Graph Memory Policy**:
   - Cumulative graph state ($G_{\le t}$) is established as the primary configuration.
   - Sliding-window graph construction is retained strictly as a separately declared sensitivity experiment; arbitrary 7-day truncation is rejected as default.
6. **Edge Multiplicity & As-Of Causal Edge Attributes**:
   - The canonical graph stores unique directed entity pairs $(u, v)$ for $R_1, R_2, R_3$, annotated with dynamic historical edge attributes: `recurrence_count` (integer $\ge 1$), `first_seen_time`, and `last_seen_time`.
   - **As-Of Query Invariant**: Every edge attribute used to score event $e_t$ must be computed exclusively from occurrences with timestamps strictly earlier than $t$ ($t' < t$).
   - Recurrence counts, last-seen timestamps, and interval statistics must be reconstructed or queried strictly as-of the event timestamp $t$.
   - **No Chunk-End Attribute Leakage**: Chunk-end or final aggregated edge attributes must **never** be reused to score earlier events in that chunk.
   - Events sharing timestamp $t$ must not update edge attributes before all events in that timestamp batch have been scored.
   - This invariant applies strictly to $R_1$, $R_2$, and $R_3$.
7. **Classical Baseline Isolation**:
   - `FirstSeenEdge` remains strictly defined on the homogeneous $R_3$ (source `HOST` $\rightarrow$ destination `HOST`) interaction graph.
   - Preserves O5 resolution: `FirstSeenEdge` serves as the classical host-connectivity baseline against which heterogeneous user-host GNN models are compared.
8. **Resource & Hardware Boundary Claims**:
   - The B9 peak RSS measurement ($701.8\text{ MB}$) characterizes the streaming diagnostic scanner only and does **not** establish GNN training feasibility.
   - Raw graph topology tensors ($<50\text{ MB}$) exclude node embeddings, optimizer states, intermediate activations, neighbor-sampled subgraph buffers, and Python/CUDA overhead.
   - The proposed $3.5\text{ GB}$ GPU VRAM allocation threshold is a **benchmark acceptance criterion** (safety ceiling for passing the benchmark), **not** prior evidence that GNN training will fit. Actual GNN training feasibility on RTX 3050 ($4\text{ GB}$ VRAM) remains formally unverified until a representative training benchmark is executed in Phase 4/5.
9. **D4 Boundary Invariance**:
   - Partition boundaries remain strictly frozen under Decision D4:
     - Training: Days 0–7 ($t \in [0, 691{,}200)$ s)
     - Validation: Days 8–11 ($t \in [691{,}200, 1{,}036{,}800)$ s)
     - Test: Days 12–14 ($t \in [1{,}036{,}800, 1{,}296{,}000)$ s)
   - Zero modifications to split timestamps or candidate pool definitions.

### 4.5 Modality Treatment
- **Authentication**: Serves as the primary backbone supplying dynamic graph nodes, typed relations ($R_1, R_2, R_3$), and event scoring targets.
- **Network Flows**: Provide independent host-connectivity evidence ($R_4$). In accordance with B9 diagnostic findings (where $86.5\%$–$91.6\%$ of authentication pairs lack contemporaneous flow records), synchronous 1-to-1 event alignment is strictly rejected. Flow telemetry informs host-level communication features and graph structure asynchronously.
- **Process Telemetry**: Provides host-internal process execution and lineage evidence ($R_5, R_6$). With $99.98\%$ host entity alignment, process telemetry initially supplies host-level behavioural node features.
- **B6 Fusion Status**: Late evidence fusion and multimodal alignment remain unresolved (Item B6 preserved). Multimodal detection must not be claimed as complete until fusion methodology is formally validated.

### 4.6 Experimental Design & Comparative Benchmarks
The experimental protocol explicitly retains four comparative graph configurations:
1. **Homogeneous `HOST -> HOST` Graph ($R_3$)**: Baseline relational representation.
2. **Bipartite `USER -> HOST` Graph ($R_1$)**: Credential-access representation.
3. **Full Heterogeneous `R1 / R2 / R3` Graph**: Multi-relational structure with joint message passing.
4. **Event-Conditioned $R_1S$ Scoring**: Conditioning edge anomaly scores on source host context $f(h_{\text{user}}, h_{\text{src\_host}}, h_{\text{dst\_host}})$.

*Note on Diagnostics vs. Detection*: Novelty percentages computed during the B9 diagnostic scan ($73.3\%$ on Val, $58.9\%$ on Test for $R_1S$) are descriptive architectural diagnostics of dataset graph dynamics, **not** model detection metrics. Detection performance is measured strictly by Recall@K under fixed daily alert budgets ($K \in \{50, 100, 500, 1000\}$).

### 4.7 Established Decisions vs. Proposed Specifications

| Category | Component | Status | Details / Scope |
| :--- | :--- | :--- | :--- |
| **Established** | Node Types (`USER`, `HOST`) | Established (A10) | Two canonical node classes extracted from authentication. |
| **Established** | Typed Directed Relations ($R_1, R_2, R_3, R_{1\text{rev}}, R_{2\text{rev}}, R_{3\text{rev}}$) | Established (A10) | Pairwise directed relations and explicit reverse relations for message passing. |
| **Established** | Event Evaluation Target | Established (D1, A10) | Canonical 4-tuple $(t, \text{src\_user}, \text{src\_computer}, \text{dst\_computer})$. |
| **Established** | $R_1S$ Event-Conditioned Scoring Context | Established (A10) | $S(e) = f(h_u, h_s, h_d)$; not represented as an ordinary pairwise edge. |
| **Established** | Atomic Timestamp-Batch Causality | Established (A7, A10) | $G_{<t}$ used to score all events at $t$; batch update post-scoring. |
| **Established** | As-Of Causal Edge Attributes | Established (A10) | All edge attributes queried as-of $t' < t$; chunk-end attribute reuse strictly prohibited. |
| **Established** | Repeated-Edge Invariant | Established (A10) | Historical occurrences $t'<t$ visible in $G_{<t}$; current event updates post-scoring. |
| **Established** | Label Isolation & Sampled Unobserved Negatives | Established (A4, D4, A10) | Unsupervised negative link sampling; Red Team labels strictly quarantined. |
| **Established** | Account-Class & Identity Shortcut Exclusion | Established (A3, C1, A10) | Account class and auth-type excluded from primary model features. |
| **Established** | Inductive Deterministic Entity Interning | Established (A10) | Separate IDs per entity; no shared unknown sink node. |
| **Established** | Cumulative Graph Primary Policy | Established (A10) | $G_{\le t}$ is the default; sliding window is a sensitivity ablation. |
| **Established** | Resource Boundary Distinction | Established (A10) | B9 scan RSS ($701.8\text{ MB}$) separated from GNN training feasibility; 3.5 GB is acceptance ceiling. |
| **Proposed** | Chronological Windowed Minibatch Training | Proposed (Phase 3/4) | Time-windowed training blocks $[t_k, t_{k+1})$ with causal edge-time masking. |
| **Proposed** | Dynamic Edge Attribute Multiplicity Vector | Proposed (Phase 3) | `recurrence_count`, `first_seen_time`, `last_seen_time`, `log_interval` as-of $t$. |
| **Proposed** | Native Heterogeneous Neighbor Sampler | Proposed (Phase 3) | Pure PyTorch/NumPy deterministic sampler without compiled C++ wheels. |
| **Proposed** | Negative Sampling Sensitivity Comparison | Proposed (Phase 3/4) | Uniform vs. degree-aware unobserved negative sampling sensitivity ablation. |
| **Proposed** | Sliding-Window Sensitivity Ablation Windows | Proposed (Phase 7) | $\Delta \in \{3\text{ days}, 7\text{ days}, 10\text{ days}\}$ comparative benchmark. |

---

## 5. Realized Execution & Phase 7–9 Governance Decisions (`D5–D8`, `O1` Resolution)

These entries record governance decisions enacted during Phase 5–9 execution while keeping all historical Phase 0–3 table entries above unchanged for provenance.

| ID | Topic | Decision Summary | Core Rationale & Constraints | Status | Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **O1** | PyG Neighbor-Sampling Backend | Resolve `O1` via custom deterministic causal CSR `HeteroNeighborSampler` (`src/graphsentinel/graph/`) without `pyg-lib` or `torch-sparse`. | Enforces strict causal pre-update edge masking (`last_seen < t`) and recursive midpoint subbatch splitting within the 4 GB VRAM budget. | Resolved | 2026-11-18 |
| **D5** | Authentication-Only Scope & Deferred Multimodal Fusion | Restrict implemented/evaluated baselines and A10 GNNs (`LogOn`) to `auth` telemetry; defer `fusion/` late fusion and `flows`/`proc` modeling. | Keeps comparative evaluation strictly matched to implemented telemetry; prevents unsupported trimodal claims while leaving `fusion/__init__.py` explicitly stubbed. | Established | 2026-12-26 |
| **D6** | Training Pause & Validation Checkpoint Selection Policy | Pause GNN training after `GATv2 Epoch 2`; record Validation checkpoint selection via `recall_at_100` (`266` matched Val positives); keep D4 Test `[1036800, 1296000)` unevaluated. | Preserves Test holdout integrity (`scripts/evaluate_gnn.py` Test evaluation not executed); transparently discloses Validation Red Team label selection and modest absolute recall. | Established | 2026-12-26 |
| **D7** | Phase 7.1–7.3 Causal Inference & Conservative Explainability | Require score-before-update atomicity, hard `[1036800, 1296000)` Test blocking, `recomputed_score_parity_status="not_verified"` separate from `score_invariance_verified`, explicit replay states (`coverage_verified` / `coverage_assumed` / `coverage_incomplete`), low-confidence T1078/T1021 candidates, and `correlative_candidate_only` (`is_confirmed_lateral_movement=false`) chains. | Prevents retrospective causal leakage, overclaimed original-score parity, unsupported attack confirmation, or disguised coverage gaps. | Established | 2026-12-25 |
| **D8** | Phase 7.4 Read-Only Dashboard & Synthetic Demo Isolation | Serve localhost-only `GET`/`HEAD` HTML (`autoescape=True`, CSP `script-src 'none'`); require persistent `SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS` banner whenever `SYNTHETIC_DEMO_MANIFEST.json` exists. | Prevents dashboard mutations, XSS, Test-data browsing, or confusion between synthetic demonstrations and LANL empirical validation results. | Established | 2026-12-25 |


