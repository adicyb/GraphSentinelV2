# Evaluation Protocol

**Status**: Synchronized v1.0 (Decision D4 Frozen; Phase 9.2 Aligned)  
**Purpose**: Define the leak-free, strictly chronological evaluation protocol, target evaluation units, label-matching criteria, performance metrics, shortcut controls, and modality ablation procedures for GraphSentinel.

---

## 1. Chronological Splitting Rules and Established Boundaries (Decision D4)

To rigorously reflect enterprise operational deployment, data must be partitioned strictly along the time axis:
- **No Random Partitioning**: Random k-fold cross-validation or uniform shuffle splitting across time is strictly prohibited, as it introduces massive temporal lookahead leakage.
- **Partition Structure**: Telemetry ordered by dataset-relative timestamp $t \in [0, 1{,}296{,}000)$ seconds (the 15-day multimodal observation window, Days 0–14) is segmented into three non-overlapping, contiguous half-open chronological blocks $[T_{\text{start}}, T_{\text{end}})$:
  - **Training Split ($0 \le t < 691{,}200$)**: Historical operational baseline spanning Days 0–7 (8 full days).
  - **Validation Split ($691{,}200 \le t < 1{,}036{,}800$)**: Operating-point selection and alert-budget tuning period spanning Days 8–11 (4 full days).
  - **Test Split ($1{,}036{,}800 \le t < 1{,}296{,}000$)**: Final holdout evaluation period evaluated in a single forward pass spanning Days 12–14 (3 full days).
- **Frozen Split Boundaries**: Exact boundary timestamps ($T_1 = 691{,}200$s, $T_2 = 1{,}036{,}800$s) are frozen under Decision D4 and stored in `configs/data.yaml`.

### 1.1 Established Split Boundaries (Candidate 3)
**Status**: Established (Decision D4, 2026-11-02)

The framework formally adopts **Candidate 3 (the custom burst-preserving chronological split)**. All partition intervals are half-open $[T_{\text{start}}, T_{\text{end}})$ in dataset-relative seconds:

| Partition | Start Time ($s$) | End Time ($s$) | Day Indices | Authentication Rows | `LOGON` Rows | Matched Positives |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **Training** | `0` | `691,200` | Days 0–7 | 133,093,586 | 56,290,254 | **50** (8.03%) |
| **Validation** | `691,200` | `1,036,800` | Days 8–11 | 65,699,648 | 27,936,638 | **266** (42.70%) |
| **Test** | `1,036,800` | `1,296,000` | Days 12–14 | 60,783,588 | 25,772,906 | **307** (49.28%) |
| **Total Window** | `0` | `1,296,000` | Days 0–14 | **259,576,822** | **109,999,798** | **623** (100.00%) |

#### 1.2 Selection Rationale and Rejection of Alternatives
1. **Selection of Candidate 3 (Burst-Preserving)**:
   - **Workday/Weekend Diurnal Baseline**: Training spans 8 full days ($0$ to $691{,}200$s), capturing the observed enterprise workday and weekend diurnal pattern: initial mid-week activity (Days 0–2), first weekend lull (Days 3–4), and the resumption of normal workweek activity (Days 5–7). This eight-day baseline captures the recurring operational cycle without being constrained to an arbitrary seven-day split.
   - **Balanced Positive Coverage**: Captures Burst 1 (Day 8: 261 positive rows; 266 total in validation) for operating-point selection / alert-budget tuning, and preserves Burst 2 (Day 12: 207 positive rows; 307 total in test) for final holdout testing.
   - **Destination-Host Novelty (Descriptive Analysis)**: In Test, 96 of 125 attacked destination hosts (76.80%) and 44 of 61 compromised users (72.13%) were never attacked in Train or Validation. These figures are descriptive population statistics of the evaluation period, not evidence that the model generalizes to unseen hosts or users.
2. **Rejection of 60/20/20 by Time**:
   - Training ($[0, 777{,}600)$s, Days 0–8) contains 311 positives, but Validation ($[777{,}600, 1{,}036{,}800)$s, Days 9–11) contains **only 5 positive rows** (all targeting a single destination host by a single user on Day 9; Days 10–11 weekend has 0).
   - *Flaw*: An incidence rate of $5 / 19{,}808{,}237$ ($2.5 \times 10^{-7}$) produces extreme statistical instability where a single alert shifts metrics by 20.0 percentage points; five known validation positives produce highly unstable estimates and provide insufficient evidence for reliable operating-point selection.
3. **Rejection of 70/15/15 by Exact Timestamp**:
   - Boundaries ($T_1 = 907{,}200$s, $T_2 = 1{,}101{,}600$s) dissect the workday at midday on Day 10 (weekend) and 18:00 on Day 12.
   - *Flaw*: Because all Day 12 positives occur before 17:55 ($t = 1{,}101{,}313$s), *all 207 Day 12 events land in Validation*, starving the Test partition to only Days 13–14 (100 positives). Furthermore, Train absorbs Day 8's 261-event burst directly into the training baseline.

#### 1.3 Methodological Constraints Governing Split D4
- **Label-Informed Design**: The split is explicitly acknowledged as label-informed because Red Team burst timing was analyzed prior to boundary selection to prevent partition starvation.
- **Strict Label Quarantine**: While split boundaries were informed by label timing, Red Team labels must strictly NEVER enter feature engineering, model training, or graph construction.
- **Observed Training Contamination**: Training contains 50 known matched Red Team events ($t \ge 150{,}885$s). These events are NOT purged using ground-truth labels. This must be characterized strictly as a **low observed labelled-positive incidence** ($50 / 56{,}290{,}254 = 8.88 \times 10^{-7}$ in `LOGON`), NEVER as a "clean" or "uncontaminated" training set.
- **Untouched Holdout**: The Test partition ($[1{,}036{,}800, 1{,}296{,}000)$s) must remain strictly quarantined and untouched during all feature engineering, model architecture exploration, and hyperparameter/threshold tuning.

---

## 2. Leakage Prevention Checklist

The evaluation framework enforces strict isolation controls across five potential leakage vectors:
1. **Temporal Leakage**: Features at time $t$ may only reference historical observations $t' < t$. Rolling statistical aggregations never look ahead into future events.
2. **Preprocessing / Scaler Leakage**: Feature scalers (e.g., `StandardScaler`, `MinMaxScaler`), categorical encoders, and frequency baselines are fit exclusively on the Training Split. Validation and Test splits are transformed using frozen training scalers.
3. **Threshold / Operating-Point Leakage**: Detection thresholds $\tau$ and operating alert budgets are tuned strictly on the Validation Split. They are never tuned or adjusted post-hoc on the Test Split. Test partition labels must never influence feature engineering, model selection, or threshold tuning.
4. **Graph Edge Lookahead Leakage**: When computing inductive graph node embeddings at time snapshot $t$, message passing graphs include only edges created at or prior to $t$.
5. **Label Leakage**: Red Team compromise events are strictly quarantined to the evaluation tier. They are never accessible to data ingestion parsers, feature builders, graph builders, or model training pipelines.

---

## 3. Evaluation Window Selection (Decision D3)

### Multimodal Evaluation Window: Days 0 to 14
**Status**: Established (Decision D3)

- **Time Window**: Dataset-relative seconds $t \in [0, 1{,}296{,}000)$ (Days 0 through 14, comprising 15 full consecutive days).
- **Justification**:
  - **Flow Density**: As measured in `artifacts/validation_full/flows_validation_report.json`, **92.29% of all network flow records** (119,960,572 of 129,977,412 rows) occur in Days 0 to 14, with dense daily volumes between 5.39M and 11.16M rows/day.
  - **Flow Dropout**: Starting on Day 15, flow volume drops sharply to sparse levels (<1.36M rows/day, dropping to 0 on Days 24–25 and effectively 0 after Day 29).
  - **Comparability Rule**: Multimodal models incorporating network flows cannot be fairly or meaningfully compared against single-modality baselines in temporal periods lacking flow records. Therefore, Days 15 and later are designated as **identity + endpoint only** (`auth`, `proc`, `dns`) and are non-comparable to the multimodal window.

---

## 4. Ground Truth Label-Matching Rule (Rule L1)

### 4.1 Label Rule L1 Definition
**Status**: Established (Decision L1, matching `docs/Decision_Log.md`)

An authentication row is classified as **positive (compromised)** if and only if:
1. Its timestamp matches a unique Red Team key on exact time: $t_{\text{auth}} == t_{\text{red}}$ ($\text{tolerance} = 0$).
2. Its source user matches the Red Team user: $\text{auth.src\_user} == \text{red.user}$.
3. Its source computer matches the Red Team source computer: $\text{auth.src\_computer} == \text{red.src}$.
4. Its destination computer matches the Red Team destination computer: $\text{auth.dst\_computer} == \text{red.dst}$.

**Operational Label Properties**:
- **Deduplication**: Exact duplicate lines in `redteam.txt.gz` (34 duplicate rows) collapse to unique ground truth keys (715 unique keys).
- **Unmatched Keys**: Exactly **14 unique Red Team keys** match no authentication row in `auth.txt.gz` at any tolerance tested (0s to 60s); their cause is unknown. These 14 keys are quarantined and reported separately.
- **Dual Recall Reporting**: To prevent artificial inflation of performance metrics:
  - **Primary Recall**: Computed against the **701 matched keys** present in telemetry.
  - **Global Recall**: Computed against all **715 ground truth keys** (where the 14 missing keys are counted as unrecovered false negatives).

### 4.2 Empirical Join Facts
**Status**: Verified Fact (Citing local report (not tracked); regenerate with scripts/join_redteam_auth.py)

From the exhaustive streaming join pass over the 501,711,164 authentication records up to the early-stop threshold ($t = 2{,}557{,}107$s):
1. **Match Count**: **701 of 715 unique Red Team keys** (98.04%) match at least one authentication row.
2. **Tolerance Sufficiency**: **Tolerance 0 is sufficient**. Zero additional unique keys match when expanding tolerance to $\pm 1$, $\pm 2$, $\pm 5$, $\pm 10$, or $\pm 60$ seconds.
3. **User Alignment Invariance**: Matching against `src_user` (`U_SRC`) and matching against `dst_user` (`U_DST`) produce identical match counts (701 matched keys, 702 matched authentication rows). In 700 of the 701 matched keys, `src_user == dst_user` in the underlying authentication telemetry.
4. **Categorical Uniformity of Matched Rows**: Among all 702 matched authentication records at tolerance 0:
   - **Orientation**: 100% `LogOn` (702 / 702)
   - **Logon Type**: 100% `Network` (702 / 702)
   - **Authentication Type**: 100% `NTLM` (702 / 702)
   - **Result**: 701 `Success` (99.86%), 1 `Fail` (0.14%)
5. **Label Ambiguity**: At tolerance 0, exactly **4 authentication rows** match a Red Team key on timestamp, source computer, and destination computer but carry a different user account (`U_NONE` matched 706 rows vs. 702 rows for `U_SRC`/`U_DST`).

---

## 5. Candidate Evaluation Sets (Decision C1)

### 5.1 Evaluated Candidate Sets
**Status**: Established (Decision C1, matching `docs/Decision_Log.md`)

Performance metrics will be evaluated and reported across two explicit candidate pools:
1. **All Authentication Rows**: Complete set of all authentication events occurring within the test split.
2. **`LogOn`-Only Rows**: Filtered subset restricted strictly to records with `orientation == 'LogOn'`.

**Domain Justification**:
- Lateral movement fundamentally involves an actor establishing credentials and logging on to remote target machines. Non-LogOn orientation events (`LogOff`, `TGS`, `TGT`, `AuthMap`, `ScreenLock`, `ScreenUnlock`) represent operational lifecycle transitions that do not correspond to initial destination machine access.
- In `auth.txt.gz`, `LogOn` accounts for 468,170,253 records (44.53% of all auth events), providing a large and realistic candidate pool.

### 5.2 Prohibition on NTLM-Based Candidate Filtering
**Status**: Established (Decision C1, matching `docs/Decision_Log.md`)

- **Explicit Prohibition**: Candidate filtering **must not be based on authentication type (e.g., filtering for `NTLM`-only records is strictly prohibited)**.
- **Rationale**: While all 702 matched Red Team authentication rows in this dataset utilized `NTLM`, filtering candidates to NTLM would represent an artificial shortcut and severe label leak. In production enterprise networks, lateral movement occurs across Kerberos and other authentication packages. Restricting candidates to NTLM would artificially inflate precision and hide real-world false alarm rates.

---

## 6. Shortcut and Contamination Controls

**Status**: Established

To ensure models learn genuine lateral traversal patterns rather than exploiting dataset artifacts:
1. **Modality Ablation Without `auth_type`**: Models must undergo ablation testing where `authentication_type` is withheld from the input feature set. This verifies whether detection capability relies on topological and behavioral movement or merely on detecting NTLM protocol tokens.
2. **No Raw Host Identifiers as Inputs**: Machine identifiers (e.g., `C17693`) must never be passed directly as raw categorical inputs or one-hot features to models. Models must learn generalizable structural, degree, and behavioral features rather than memorizing compromised host IDs.
3. **Source-Host Concentration & Disaggregated Reporting**: In the Red Team ground truth, **95.52% of all compromise events** (683 of 715 unique keys) and **96.79% of window positives** (603 of 623 rows) originate from a single source host (`C17693`). Evaluation metrics must be reported both overall and disaggregated across individual source hosts (`C17693`, `C22409`, `C19932`, `C18025`) to transparently assess performance outside the dominant staging machine.
4. **Destination-Host Novelty as Descriptive Statistic**: While 76.80% of attacked destination hosts in the Test split (96 of 125) are novel (unattacked in Train or Val), destination-host novelty must be reported strictly as a **descriptive population statistic**, NOT as mathematical proof of model generalization.
5. **Correlated Bursts vs. Independent Samples**: Compromise events within Red Team bursts (Day 8 and Day 12) exhibit tight temporal and topological coupling (e.g., rapid outward fan-outs from a common staging host). Individual compromise records must not be treated as independent, identically distributed (i.i.d.) statistical samples without explicit justification.
6. **Observed Training Contamination (Low Labelled-Positive Incidence)**: The earliest Red Team compromise event occurs at $t = 150{,}885$ seconds (Day 1.75). The Training partition contains 50 known matched Red Team positive events. Because ground-truth labels are strictly quarantined to the evaluation tier, these events are NOT purged using labels. This training period is characterized strictly as exhibiting **low observed labelled-positive incidence** ($50 / 56{,}290{,}254 = 8.88 \times 10^{-7}$ in `LOGON`), NEVER as a "clean" or "uncontaminated" baseline.
7. **Prohibition of Multi-Hop Claims**: Chaining sensitivity analysis confirmed that Red Team compromises form star-like one-hop fan-outs with zero chains of depth $\ge 2$. Claims of multi-hop path detection, graph chain tracing, or stepping-stone discovery are unsupported by the dataset and are strictly prohibited.

---

## 7. Performance Metrics, Denominators, and Operating-Point Selection

Because enterprise intrusions exhibit extreme class imbalance and lack verified negative ground truth, standard evaluation metrics must be interpreted under strict methodological constraints.

### 7.1 Evaluation Without Negative Ground Truth (Absence of Benign Labels)
- **Unlabeled Telemetry Is Unknown (Not Benign)**: In enterprise telemetry, unlabeled records cannot be assumed or treated as benign. Red Team annotations represent sparse, partial positive ground truth; benign background activity is unverified.
- **Conventional PR-AUC, True Precision, and True FPR Unsupported**: Conventional Precision-Recall Area Under the Curve (PR-AUC), true precision, and true False Positive Rate (FPR) require defensible, confirmed negative labels ($Y = 0$). Because no verified negative population exists in enterprise authentication telemetry, conventional PR-AUC, true precision, and true FPR are mathematically unsupported without defensible negative labels and are strictly prohibited from being claimed or reported.
- **Scientifically Defensible Evaluation Metrics**: Rather than unsupported precision curves or ungrounded pseudo-metrics, model performance is evaluated using well-defined known-positive ranking metrics and operational SOC investigation budgets:
  1. **Known-Positive Rank Distributions**: Measuring the empirical score distribution, percentile ranks, and reciprocal ranks of verified Red Team compromise events among all candidate events.
  2. **Recall@K (Alert-Budget Sensitivity)**: Detection recall achieved when inspecting the top-$K$ highest-scoring candidate events per operational evaluation period ($K \in \{50, 100, 500, 1000\}$ alerts/day).
  3. **Alerts Unmatched to Red Team Ground Truth at K**: The volume and proportion of unverified alerts triggered within budget $K$, characterizing operational investigation load without conflating unlabeled events with verified negatives.

### 7.2 Ranking and Denominator Policies
- **Recall@K Alert Budgets**: Evaluated at standard operational SOC investigation budgets (e.g., $K = 50, 100, 500, 1000$ alerts per day).
- **Dual Denominators (Scope-Specific Recall)**: Recall against known Red Team events must explicitly state its denominator and evaluation scope:
  - **Multimodal Window (Days 0–14)**:
    - Telemetry Recall: $\text{Recall}_{\text{telemetry, window}} = \frac{\text{Detected Matched Positives}}{623}$ (evaluating recoverable telemetry events).
    - Global Recall: $\text{Recall}_{\text{global, window}} = \frac{\text{Detected Matched Positives}}{637}$ (counting the 14 zero-match keys as unrecovered false negatives).
  - **Full Dataset (Days 0–57)**:
    - Telemetry Recall: $\text{Recall}_{\text{telemetry, full}} = \frac{\text{Detected Matched Positives}}{701}$.
    - Global Recall: $\text{Recall}_{\text{global, full}} = \frac{\text{Detected Matched Positives}}{715}$.
- **Alerts Unmatched to Red Team Ground Truth**: High-scoring unlabeled events must be reported strictly as **"Alerts Unmatched to Red Team Ground Truth"** (reported as count/proxy rates), NEVER conflated into an unverified False Positive Rate.

### 7.3 Validation Operating-Point Selection (Not Supervised Calibration)
- **Predefined Operational Alert Budgets**: The alert budgets $K \in \{50, 100, 500, 1000\}$ alerts/day are predefined evaluation operating points. Recall@K is reported at each predefined budget. Operating budgets $K$ must not be selected by maximizing known-positive recall on validation.
- **Operating Score Threshold Derivation**: If a score threshold is needed to implement a particular budget, derive it from the validation score distribution and document the procedure.
- **Unchanged Application to Test Partition**: Apply the selected operating procedure unchanged to the Test partition ($[1{,}036{,}800, 1{,}296{,}000)$s, Days 12–14).
- **Distinction Between Threshold Selection and Optimization**: Preserve the distinction between selecting an operating threshold and optimizing a model against validation labels. Selecting an operating threshold satisfies an operational investigation constraint; it is not a mechanism for fitting model weights or optimizing classification boundaries against labels.
- **No Supervised Probability Calibration**: Because ground-truth negative labels do not exist, this process must not be described as supervised probability calibration (e.g., Platt scaling or isotonic regression).
- **Strict Test Holdout Integrity**: Test partition labels must never influence feature engineering, model architecture selection, hyperparameter tuning, or threshold selection. The Test partition is evaluated strictly in a single holdout forward pass.

---

## 8. Early-Detection Metrics

### 8.1 Hop Index Dropped
**Status**: Established (Metric Dropped, Decision D2)

- **Finding**: In local report (not tracked); regenerate with scripts/inspect_redteam.py, chaining sensitivity analysis revealed **zero chains of depth $\ge 2$** across all linking time gaps tested (from 60 seconds to 24 hours).
- **Cause**: Rather than multi-hop path sequences ($A \to B \to C \to D$), LANL Red Team compromises manifest as **one-hop fan-outs** where a compromised root machine authenticates outward to multiple targets ($A \to B_1, A \to B_2, \dots, A \to B_k$).
- **Action**: The hop-index metric is formally dropped because it is unsupported by the ground truth structure. Claims of multi-hop path detection or graph chain tracing are strictly prohibited.

### 8.2 Replacement Early-Detection Metrics *(Defined Protocol — Not Executed in Current Auth-Only Runs)*
**Status**: Defined (Decision D2; **not computed** in current Phase 5.3 / Phase 6.4–6.5 authentication-only benchmarks)

Decision D2 defines two replacement operational concepts for future intrusion-episode analysis (requiring Open Item `B7` episode boundary rules):
1. **Detection Latency per Episode**: Elapsed dataset-relative seconds between the initial compromise timestamp of an intrusion episode and the first alert raised by the model:
   $$\text{Latency} = t_{\text{first\_alert}} - t_{\text{episode\_start}}$$
2. **Fan-Out Breadth at First Detection**: The number of distinct destination hosts compromised within an episode prior to the model raising its initial alarm:
   $$B = |\{H_1, H_2, \dots, H_k\}|$$
- *Episode Definition*: Formal rule grouping Red Team events into discrete episodes remains Open Item `B7`. No latency or fan-out breadth performance numbers are claimed in the current repository deliverables.

---

## 9. Modality Ablation Same-Window Rule *(Deferred Multimodal Requirement)*

To establish scientific rigor if multimodal fusion (`fusion/`) is implemented in future work:
- **Rule**: All model variants (single-modality and fused models) must be evaluated over the **exact same temporal window** (`Days 0–14`) utilizing identical candidate event samples.
- Missing telemetry channels during the shared window must be handled explicitly rather than dropping events.

---

## 10. Realized D4 Validation Benchmark Summary (Phase 5.3 & Phase 6.4–6.5)

All empirical metrics implemented and verified to date were measured exclusively on the **D4 Validation split (`t in [691200, 1036800)`, `27,936,638` `LogOn` candidates, `266` matched Red Team positives)**:

| Model / Checkpoint | R@50 | R@100 | R@500 | R@1000 | MRR | Execution & Selection Notes |
|---|---:|---:|---:|---:|---:|---|
| `FirstSeenEdge` (`R3`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000147 | Auth baseline (`0/266` inside daily top-1000) |
| `IsolationForest` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000000 | `< 5e-7` MRR; auth 35D baseline |
| `OneClassSVM` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000014 | Fitted on `20,000`-row (`0.0355%`) train subsample |
| `HeteroGraphSAGE` (Epoch 1) | 0.0000 | 0.0113 | 0.1090 | 0.1654 | 0.000415 | A10 `LogOn` GNN (`3/266` at `R@100`) |
| `HeteroGAT` / `GATv2` (Epoch 1) | 0.0038 | 0.0113 | 0.1053 | **0.2256** | 0.000582 | A10 `LogOn` GNN (`60/266` at `R@1000`) |
| `HeteroGAT` / `GATv2` (Epoch 2) | **0.0075** | **0.0188** | **0.1353** | 0.1729 | **0.000725** | Highest `recall_at_100` (`5/266`); training paused |

### Methodological Disclosures
- **Validation Red Team label usage:** Checkpoints were compared and selected using **Validation Red Team labels (`266` positives)** via `recall_at_100`.
- **Paused training & untouched Test:** GNN training is currently **paused after GATv2 Epoch 2**. The **D4 Test partition (`[1036800, 1296000)`, `307` matched positives) has NOT been evaluated.**
- **Weak absolute validation recall & oracle cap:** Day-8 bursts (`261` positives in one day) cap daily-budget `R@50` at `20.68%` and `R@100` at `39.47%`; observed Validation recall (`0.75%–1.88%` at `R@50–R@100`) remains modest.
- **No negative ground truth:** Unmatched high-scoring alerts are unverified events, never confirmed benign false positives.

