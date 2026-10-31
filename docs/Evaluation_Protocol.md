# Evaluation Protocol

**Status**: DRAFT v0.2 (Incorporating Verified Empirical Join Facts and Proposed Evaluation Protocols)  
**Purpose**: Define the leak-free, strictly chronological evaluation protocol, target evaluation units, label-matching criteria, performance metrics, shortcut controls, and modality ablation procedures for GraphSentinel.

---

## 1. Chronological Splitting Rules and Proposed Boundaries

To rigorously reflect enterprise operational deployment, data must be partitioned strictly along the time axis:
- **No Random Partitioning**: Random k-fold cross-validation or uniform shuffle splitting across time is strictly prohibited, as it introduces massive temporal lookahead leakage.
- **Partition Structure**: Telemetry ordered by timestamp $[T_0, T_{max}]$ is segmented into three non-overlapping chronological blocks:
  - **Training Split ($T_0 \le t < T_1$)**: Historical operational baseline.
  - **Validation Split ($T_1 \le t < T_2$)**: Intermediate calibration period used exclusively for score calibration and threshold optimization.
  - **Test Split ($T_2 \le t \le T_{max}$)**: Final holdout evaluation period evaluated in a single forward pass.
- **Frozen Split Boundaries**: Exact boundary timestamps ($T_1, T_2$) are frozen during Phase 3 and stored in `configs/data.yaml`.

### 1.1 Split Boundaries [TBD]
**Status**: Proposed

Exact chronological cutoffs ($T_1, T_2$) are currently under determination [TBD]. The following verified dataset facts govern boundary selection:
1. **Red Team Label Distribution per Day Index** (from local report (not tracked); regenerate with scripts/inspect_redteam.py):
   - Day 1: 10 keys (first compromise at $t = 150{,}885$s / Day 1.75)
   - Day 2: 15 keys
   - Day 5: 21 keys
   - Day 6: 3 keys
   - Day 7: 1 key
   - **Day 8**: 273 keys (38.18% of all unique keys; primary burst)
   - Day 9: 5 keys
   - **Day 12**: 209 keys (29.23% of all unique keys; secondary burst)
   - **Day 13**: 75 keys (10.49%)
   - Day 14: 25 keys (3.50%)
   - *(Days 15–29 contain remaining 82 keys; days 0, 3, 4, 10, 11 contain 0 keys)*
   - Within Days 0–14, there are 633 unique Red Team compromise keys (88.53% of total).
2. **Weekly Operational Activity Cycles**:
   - `auth` and `proc` per-day volume exhibits distinct cyclical patterns corresponding to 7-day workweek cycles (e.g., lower authentication and process volumes during weekend periods, higher weekday volume). Split boundaries must align with operational cycle boundaries rather than arbitrarily cutting through active bursts.

---

## 2. Leakage Prevention Checklist

The evaluation framework enforces strict isolation controls across five potential leakage vectors:
1. **Temporal Leakage**: Features at time $t$ may only reference historical observations $t' < t$. Rolling statistical aggregations never look ahead into future events.
2. **Preprocessing / Scaler Leakage**: Feature scalers (e.g., `StandardScaler`, `MinMaxScaler`), categorical encoders, and frequency baselines are fit exclusively on the Training Split. Validation and Test splits are transformed using frozen training scalers.
3. **Threshold / Calibration Leakage**: Detection thresholds $\tau$ and score calibration curves (e.g., Platt scaling, isotonic regression) are tuned strictly on the Validation Split. They are never tuned or adjusted post-hoc on the Test Split.
4. **Graph Edge Lookahead Leakage**: When computing inductive graph node embeddings at time snapshot $t$, message passing graphs include only edges created at or prior to $t$.
5. **Label Leakage**: Red Team compromise events are strictly quarantined to the evaluation tier. They are never accessible to data ingestion parsers, feature builders, graph builders, or model training pipelines.

---

## 3. Evaluation Window Selection (Decision D3)

### Multimodal Evaluation Window: Days 0 to 14
**Status**: Proposed

- **Time Window**: Dataset-relative seconds $t \in [0, 1{,}296{,}000]$ (Days 0 through 14, comprising 15 full consecutive days).
- **Justification**:
  - **Flow Density**: As measured in `artifacts/validation_full/flows_validation_report.json`, **92.29% of all network flow records** (119,960,572 of 129,977,412 rows) occur in Days 0 to 14, with dense daily volumes between 5.39M and 11.16M rows/day.
  - **Flow Dropout**: Starting on Day 15, flow volume drops sharply to sparse levels (<1.36M rows/day, dropping to 0 on Days 24–25 and effectively 0 after Day 29).
  - **Comparability Rule**: Multimodal models incorporating network flows cannot be fairly or meaningfully compared against single-modality baselines in temporal periods lacking flow records. Therefore, Days 15 and later are designated as **identity + endpoint only** (`auth`, `proc`, `dns`) and are non-comparable to the multimodal window.

---

## 4. Ground Truth Label-Matching Rule (Rule L1)

### 4.1 Label Rule L1 Definition
**Status**: Proposed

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
**Status**: Proposed

Performance metrics will be evaluated and reported across two explicit candidate pools:
1. **All Authentication Rows**: Complete set of all authentication events occurring within the test split.
2. **`LogOn`-Only Rows**: Filtered subset restricted strictly to records with `orientation == 'LogOn'`.

**Domain Justification**:
- Lateral movement fundamentally involves an actor establishing credentials and logging on to remote target machines. Non-LogOn orientation events (`LogOff`, `TGS`, `TGT`, `AuthMap`, `ScreenLock`, `ScreenUnlock`) represent operational lifecycle transitions that do not correspond to initial destination machine access.
- In `auth.txt.gz`, `LogOn` accounts for 468,170,253 records (44.53% of all auth events), providing a large and realistic candidate pool.

### 5.2 Prohibition on NTLM-Based Candidate Filtering
**Status**: Proposed Rule

- **Explicit Prohibition**: Candidate filtering **must not be based on authentication type (e.g., filtering for `NTLM`-only records is strictly prohibited)**.
- **Rationale**: While all 702 matched Red Team authentication rows in this dataset utilized `NTLM`, filtering candidates to NTLM would represent an artificial shortcut and severe label leak. In production enterprise networks, lateral movement occurs across Kerberos and other authentication packages. Restricting candidates to NTLM would artificially inflate precision and hide real-world false alarm rates.

---

## 6. Shortcut and Contamination Controls

**Status**: Proposed

To ensure models learn genuine lateral traversal patterns rather than exploiting dataset artifacts:
1. **Modality Ablation Without `auth_type`**: Models must undergo ablation testing where `authentication_type` is withheld from the input feature set. This verifies whether detection capability relies on topological and behavioral movement or merely on detecting NTLM protocol tokens.
2. **No Raw Host Identifiers as Inputs**: Machine identifiers (e.g., `C17693`) must never be passed directly as raw categorical inputs or one-hot features to models. Models must learn generalizable structural, degree, and behavioral features rather than memorizing compromised host IDs.
3. **Per-Source-Host Metric Reporting**: In the Red Team ground truth, **95.52% of all compromise events** (683 of 715 unique keys) originate from a single source host (`C17693`). Evaluation must report detection metrics overall and disaggregated across individual source hosts to assess generalization.
4. **Early-Training Contamination Awareness**: The earliest Red Team compromise event occurs at $t = 150{,}885$ seconds (Day 1.75). Red Team activity is present during early baseline collection days; training data hygiene and unsupervised anomaly baselines must account for this baseline activity.

---

## 7. Performance Metrics and Denominators

Because enterprise intrusions exhibit extreme class imbalance, standard accuracy and receiver operating characteristic curves (ROC-AUC) are uninformative.

### 7.1 Precision-Recall Area Under the Curve (PR-AUC)
- Primary metric evaluating detection trade-offs across decision thresholds.
- Evaluated on authentication candidate event scores against matched ground truth labels under Rule L1.

### 7.2 Ranking and Denominator Policies
- **Recall@K**: Evaluated at standard operational alert budgets (e.g., $K = 50, 100, 500, 1000$).
- **Dual Denominators**: Reported both as:
  - $\text{Recall}_{\text{telemetry}} = \frac{\text{Detected Compromises}}{701}$ (among verifiable telemetry events)
  - $\text{Recall}_{\text{global}} = \frac{\text{Detected Compromises}}{715}$ (among all ground truth keys)
- **Alerts Unmatched to Red Team Ground Truth**: High-scoring unlabeled events must be reported separately as "Alerts Unmatched to Red Team Ground Truth" rather than conflated into an unverified False Positive Rate.

---

## 8. Early-Detection Metrics

### 8.1 Hop Index Dropped
**Status**: Proposed (Metric Dropped)

- **Finding**: In local report (not tracked); regenerate with scripts/inspect_redteam.py, chaining sensitivity analysis revealed **zero chains of depth $\ge 2$** across all linking time gaps tested (from 60 seconds to 24 hours).
- **Cause**: Rather than multi-hop path sequences ($A \to B \to C \to D$), LANL Red Team compromises manifest as **one-hop fan-outs** where a compromised root machine authenticates outward to multiple targets ($A \to B_1, A \to B_2, \dots, A \to B_k$).
- **Action**: The hop-index metric is dropped because it is unsupported by the ground truth structure.

### 8.2 Replacement Early-Detection Metrics
**Status**: Proposed

The hop-index metric is replaced by two operational metrics:
1. **Detection Latency per Episode**: Elapsed dataset-relative seconds between the initial compromise timestamp of an intrusion episode and the first alert raised by the model:
   $$\text{Latency} = t_{\text{first\_alert}} - t_{\text{episode\_start}}$$
2. **Fan-Out Breadth at First Detection**: The number of distinct destination hosts compromised within an episode prior to the model raising its initial alarm (evaluating how many machines an attacker touches before detection).
- *Episode Definition*: Formal rule grouping Red Team events into discrete episodes is currently [TBD].

---

## 9. Modality Ablation Same-Window Rule

To establish scientific rigor in evaluating multimodal fusion (Hypotheses H1–H4):
- **Rule**: All model variants—including single-modality baselines (auth-only, flows-only, proc-only) and hybrid fused models—must be evaluated over the **exact same temporal test window** (within Days 0–14) utilizing identical event samples.
- Evaluating baselines on differing time slices or subsets invalidates comparative claims.
- Missing telemetry channels during the shared test window must be processed through an explicit availability mask rather than dropping events.
