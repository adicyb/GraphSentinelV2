# Contribution Register

**Status**: DRAFT v0.1  
**Purpose**: Track intended scientific and engineering contributions (N1 through N6), the empirical evidence required to validate each claim, and current validation status.

---

## 1. Scientific Context and Novelty Policy

> [!IMPORTANT]
> **Novelty Notice**: All prospective contributions listed below represent intended research aims and engineering objectives. Formal claims of academic or technical novelty are **unconfirmed pending a comprehensive literature review** across graph learning for intrusion detection and enterprise lateral movement detection.

The research framework investigates the core question:
*Does combining behavioral anomaly detection with relational graph-based learning over multimodal enterprise telemetry improve detection and early identification of lateral movement compared with standalone behavioral detectors?*
Any performance or capability improvement is treated as an empirical hypothesis to be proven through rigorous experimentation, never as a foregone conclusion.

---

## 2. Contribution Claims Register

| ID | Intended Contribution Claim | Core Objective | Required Verifiable Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| **N1** | **Multimodal Evidence Integration** | Unify disparate enterprise streams (authentication logs, network flows, process executions) into a coherent canonical graph structure. | Streaming parsers and dynamic heterogeneous graph constructor in `src/graphsentinel/` handling multimodal records under a single temporal framework. | Not started |
| **N2** | **Hybrid Evidence Fusion** | Formulate a robust late-fusion scoring framework $S_{hybrid} = f(S_{behavior}, S_{graph}, S_{temporal})$ with explicit missing-modality indicator masking. | Implementation of masked fusion layer; empirical demonstration that fusion handles absent telemetry streams without catastrophic degradation. | Not started |
| **N3** | **Controlled Behavioral vs. Relational Comparison** | Conduct a rigorous, head-to-head empirical comparison between tabular behavioral baselines (IF, OC-SVM) and relational GNNs (GraphSAGE, GAT). | Logged benchmark results on identical test splits and evaluation windows directly measuring the incremental value of graph relational structure. | Not started |
| **N4** | **Early-Detection Evaluation Protocol** | Early-detection evaluation via detection latency and fan-out breadth (hop index not supported by the labels). | Automated detection latency and fan-out breadth metric computation per episode across test compromise events. | Not started |
| **N5** | **Systematic Modality Ablations** | Quantify the isolated contribution of each telemetry modality (auth-only, flows-only, proc-only, auth+flows, full fusion). | Standardized ablation test suite executing across identical test windows; ablation comparison table logged to `artifacts/`. | Not started |
| **N6** | **Reproducible, Leak-Free Open Pipeline** | Provide an open-source, leak-free, strictly chronological pipeline conforming to reproducible evaluation standards. | Fully passing automated test suite; strict chronological splits; isolated ground truth; configuration tracking; no data leakage. | Not started |

---

## 3. Associated Research Hypotheses

Validation of the contribution claims directly tests four foundational research hypotheses:
- **H1 (Relational Evidence)**: Relational Graph Neural Network models capture topological and credential-traversal patterns that cannot be detected by isolated tabular behavioral anomaly baselines.
- **H2 (Multimodal Value)**: Combining authentication, process, and network flow modalities yields superior lateral movement detection compared to single-modality detectors.
- **H3 (Temporal Early Detection)**: Temporal behavioral and relational graph modeling reduces detection latency and identifies lateral movement activity at early compromise fan-out breadth.
- **H4 (Hybrid Complementarity)**: Late fusion of behavioral baselines and relational graph models optimizes the precision-recall trade-off under extreme class imbalance.
