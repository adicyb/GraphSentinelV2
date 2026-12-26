# Glossary of Terms and Concepts

**Status**: Synchronized (Aligned with A10 Authentication-Only Scope & D4 Protocol)  
**Purpose**: Provide clear, plain-language definitions of key cybersecurity, machine learning, and graph concepts utilized throughout GraphSentinel.

---

### Lateral Movement
The phase of a cyberattack where an adversary, having already gained initial access to a single computer, navigates across the enterprise network to access other hosts, servers, or sensitive data repositories. Attackers typically use legitimate credentials, administrative tools, and normal network protocols to blend in with everyday traffic.

### Heterogeneous Graph
A network or graph representation containing multiple node types and directed relation types. In GraphSentinel's **implemented Decision A10 architecture**, nodes are restricted to `USER` and `HOST`, linked via six directed authentication (`LogOn`) relations (`R1`: `logon_to`, `R2`: `originates_at`, `R3`: `communicates_with`, and explicit reverse channels `R1_rev`, `R2_rev`, `R3_rev`). *(Historical Phase 0–1 drafts also proposed `PROCESS` and `SERVICE` nodes, which remain deferred and unimplemented.)*

### GraphSAGE (Sample and Aggregate)
A machine learning algorithm for graphs that learns how to represent nodes by summarizing information from their sampled temporal neighborhoods. GraphSentinel implements relation-aware `HeteroGraphSAGE` (`EdgeConditionedSAGEConv`), allowing inductive scoring over newly observed users and hosts without retraining from scratch.

### Graph Attention Network (GAT / GATv2)
A graph neural network architecture that uses an attention mechanism (`GATv2Conv` in GraphSentinel's `HeteroGAT`) to weight neighbor messages across relation channels when building entity representations. Note that attention weights summarize neighbor influence heuristics and do **not** constitute causal proof.

### Isolation Forest
An unsupervised machine learning algorithm designed to identify anomalies. It isolates observations via random feature splits; anomalous feature vectors tend to require fewer splits on average to isolate in shorter paths.

### One-Class Support Vector Machine (One-Class SVM)
An unsupervised boundary detector that models the high-density support of historical training behavior and flags outliers lying outside that boundary. Under Decision **A4/D4**, GraphSentinel fits `OneClassSVM` on a `20,000`-row Training `LogOn` subsample where labels are absent during training and unlabeled rows are **not** guaranteed benign negatives.

### Link Prediction / Tripartite Event Scoring
Evaluating the anomaly score of a temporal interaction against historical structure. GraphSentinel's `TripartiteEventScoringHead` scores each candidate authentication event from `[h_user || h_src_host || h_dst_host]` queried strictly prior to commit time (`t' < t`).

### Recall@K and Mean Reciprocal Rank (MRR) *(Active D4 Metrics)*
The primary evaluation metrics used in GraphSentinel (`Evaluation_Protocol.md` §7). `Recall@K` measures the fraction of known matched Red Team positives captured within a fixed daily SOC investigation budget ($K \in \{50, 100, 500, 1000\}$ alerts/day). `MRR` measures the mean reciprocal rank $1 / \text{rank}$ of known matched positives across the full evaluated candidate stream (`27,936,638` rows in D4 Validation).

### Correlative Candidate Attack Chain *(Phase 7.3 — Candidate Only)*
A chronological sequence of ranked alerts grouped by shared user or host entities (`src_user`, `dst_user`, `src_computer`, `dst_computer`) inside a time window. In GraphSentinel, chains are explicitly marked `correlative_candidate_only` (`is_confirmed_lateral_movement=False`); they assist analyst triage and do **not** represent confirmed lateral movement or experimentally validated multi-hop detection accuracy.

### Precision-Recall Area Under the Curve (PR-AUC) *(Prohibited in D4)*
A threshold-free metric requiring verified negative ground truth ($Y = 0$). **Prohibited in GraphSentinel (`Evaluation_Protocol.md` §7.1)** because LANL unlabeled authentication events are unverified (unknown, not confirmed benign).

### Hop Index *(Dropped Under Decision D2)*
A historical literature metric measuring how many hops along a multi-hop path an intrusion progresses before detection. **Dropped in GraphSentinel (`Decision D2`)** because LANL Red Team compromises form star-like one-hop fan-outs with zero chains of depth $\ge 2$.

### Detection Latency *(Defined Concept — Unmeasured)*
The elapsed time between an intrusion episode's start and first alert (`Evaluation_Protocol.md` §8.2). Defining discrete episode boundaries remains `Open Item B7`; no detection latency or fan-out breadth results have been benchmarked in GraphSentinel.

### Data Leakage
A critical methodological flaw where future information or evaluation labels influence training features, scaling, graph state, or selection thresholds. GraphSentinel enforces strict chronological `t' < t` causality and Red Team label quarantine.

### Chronological Split (Decision D4)
A time-ordered partition where Training (`[0, 691200)` s), Validation (`[691200, 1036800)` s), and held-out Test (`[1036800, 1296000)` s) occupy contiguous non-overlapping intervals. No GNN Test-partition evaluation has been performed.

### Red Team
Authorized penetration testers whose logged actions (`redteam.txt.gz`) provide sparse, partial positive ground truth used strictly in offline evaluation (never during training or dashboard inference). Unmatched authentication events are unknown/unverified, never guaranteed benign.
