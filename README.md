# GraphSentinel: An Open, Multimodal Graph Neural Network Framework for Lateral Movement Detection in Enterprise Networks

GraphSentinel is a multimodal, temporal graph-learning framework designed to detect stealthy lateral movement across enterprise networks. By unifying authentication streams, process executions, and network flows into a dynamic heterogeneous graph, GraphSentinel fuses tabular behavioral anomaly signals with relational graph topology to expose adversary traversal while maintaining strict research integrity. The pipeline is designed to prevent temporal and label data leakage via strictly chronological evaluation, to be verified by dedicated pipeline tests once implemented.

## Problem Statement
In enterprise environments, adversaries who achieve initial access rarely remain static on a single host. Instead, they perform lateral movement—traversing network hosts using stolen legitimate credentials, remote management protocols, and living-off-the-land techniques. Because these activities blend into legitimate system administration traffic, traditional host-level endpoint detection solutions suffer from high false-positive rates or detect intrusions only after significant operational damage has occurred. Isolating attacker hops within massive, sparse authentication graphs without generating analyst alert fatigue remains an open challenge.

## Approach
GraphSentinel plans to address lateral movement through a tri-part evidence fusion paradigm:
1. **Behavioral Anomaly Profiling**: Unsupervised baseline models (such as Isolation Forest and One-Class SVM) to capture deviations in individual user and host authentication frequency, failure ratios, and logon timing.
2. **Relational Graph Learning**: Candidate Graph Neural Network architectures (including GraphSAGE and Graph Attention Networks) to model structural network topology and anomalous interaction edges. The specific GNN training objective (such as link prediction vs. node/edge anomaly scoring) is an open decision (B1 in `docs/Decision_Log.md`).
3. **Temporal Evidence Fusion**: Candidate evidence fusion combining behavioral, relational, and temporal indicators to reconstruct coherent multi-hop attack chains. Missing-modality handling strategy (B5) and the specific fusion formulation and threshold selection method (B6) are open decisions listed in `docs/Decision_Log.md`.

## Status
> **Environment setup, streaming telemetry ingestion with full-dataset validation, and evaluation-side data analysis (Red Team inspection, ground-truth join, and candidate pool analysis) are implemented and tested. Models, feature engineering, dynamic graph construction, and evidence fusion are not yet implemented.**

## Planned Capabilities (PLANNED)
- [PLANNED] **Multimodal Telemetry Ingestion**: Streaming parsers for authentication logs, process executions, network flows, and sparse Red Team labels.
- [PLANNED] **Unified Schema Normalization**: Standardized `SecurityEvent` representations with dataset-relative timestamps and string-preserved port identifiers.
- [PLANNED] **Dynamic Heterogeneous Graph Construction**: Temporal graphs with User, Host, Process, and Service nodes connected by directed interaction edges.
- [PLANNED] **Behavioral Anomaly Baselines**: Tabular profiling and unsupervised anomaly scoring via Isolation Forest and One-Class SVM.
- [PLANNED] **Graph Neural Network Relational Learning**: Mini-batch link prediction via GraphSAGE and Graph Attention Networks (GAT).
- [PLANNED] **Missing-Modality-Aware Evidence Fusion**: Late fusion combining behavioral, relational, and temporal scores with explicit indicator masks.
- [PLANNED] **Temporal Attack-Chain Correlation**: Multi-hop path tracing to correlate disconnected alerts into actionable incident campaigns.
- [PLANNED] **Rigorous Leak-Free Evaluation Harness**: Chronological evaluation protocol computing PR-AUC, detection latency, and modality ablations.
- [PLANNED] **Interactive Replay & Analyst Interface**: CLI event replay harness and lightweight analytical dashboard.

## Repository Layout
```
GRAPHSENTINALv2/
├── configs/            # Parameter schemas for system, data, features, and models
├── data/               # Local data directories (raw/, interim/, processed/, samples/)
├── docs/               # Comprehensive project documentation and architecture diagrams
│   └── diagrams/       # System, data flow, schema, and protocol Mermaid diagrams
├── models/             # Serialized model checkpoints and weights
├── artifacts/          # Evaluation metrics, ablation logs, and figures
├── logs/               # Execution and run logs
├── notebooks/          # Exploratory research and analysis notebooks
├── scripts/            # Standalone execution stubs for pipeline stages
├── src/graphsentinel/  # Core framework source code
│   ├── ingestion/      # Telemetry parsers and chunked stream loaders
│   ├── schema/         # Canonical event schemas and entity definitions
│   ├── features/       # Tabular behavioral profiling and window aggregators
│   ├── graph/          # Dynamic graph construction and PyG converters
│   ├── detection/      # Anomaly scorers, calibration, and threshold tuners
│   ├── models/         # Baseline and GNN model architectures
│   ├── fusion/         # Multimodal late-fusion engine
│   ├── attack_chain/   # Temporal correlation and multi-hop clustering
│   ├── evaluation/     # Leak-free evaluation and ablation suite
│   ├── explainability/ # Subgraph interpretability and analyst evidence summaries
│   ├── dashboard/      # Analyst inspection interface
│   └── utils/          # Shared helpers and serialization routines
├── tests/              # Structural and unit test suites
├── pyproject.toml      # Project build metadata and tool configurations
├── requirements.txt    # Unpinned dependency manifest
├── CONTRIBUTING.md     # Contribution rules, branch workflow, and testing policies
├── CHANGELOG.md        # Version history and milestone tracking
└── LICENSE_NOTES.md    # Licensing information and dataset usage terms
```

## Data Policy
- **Raw data is never committed to version control**: The Los Alamos National Laboratory (LANL) dataset and intermediate extracted files must reside strictly in local `data/` directories and are enforced as ignored by `.gitignore`.
- **Reproducibility artifacts**: Only synthetic sample events, schema definitions, and non-sensitive run metadata are permitted in repository commits.

## Research Integrity
GraphSentinel adheres to strict scientific standards:
- **No Label Leakage**: Telemetry is strictly partitioned chronologically. Feature scalers and encoders are fitted exclusively on training data. Calibration and classification thresholds are tuned solely on the validation partition. Test partition events are evaluated in a single forward pass without future lookahead.
- **Chronological Evaluation**: All evaluation respects temporal ordering to model genuine enterprise operational reality. Cross-validation with random splitting across time is strictly prohibited.
- **Red Team Labels as Sparse Partial Ground Truth**: Red Team annotations represent partial positive labels only and are isolated strictly to the evaluation harness. Unlabeled events are treated as unknown rather than assumed true negatives.
- **Hypotheses, Not Assumed Results**: System efficacy improvements are empirical research hypotheses (H1–H4) to be tested rigorously, not pre-claimed achievements.

## Documentation
For complete architectural, design, and experimental specifications, refer to the documentation index in [docs/README.md](docs/README.md):
- [PRD.md](docs/PRD.md): Product Requirements and Engineering Scope
- [Architecture.md](docs/Architecture.md): System Architecture and Component Specifications
- [Design.md](docs/Design.md): Detailed Component and Data Model Design
- [Phases.md](docs/Phases.md): Phased Implementation Roadmap and Gating Criteria
- [Data_Dictionary.md](docs/Data_Dictionary.md): Telemetry Schemas and Ingestion Formats
- [Evaluation_Protocol.md](docs/Evaluation_Protocol.md): Leak-Free Evaluation and Ablation Protocol
- [Contribution_Register.md](docs/Contribution_Register.md): Research Novelty Claims and Verification Register
- [Decision_Log.md](docs/Decision_Log.md): Established and Open Architectural Decisions
- [Risks.md](docs/Risks.md): Technical Risks and Resource Mitigation Strategies
- [Glossary.md](docs/Glossary.md): Terminology and Concept Definitions

## License
Project licensing is currently undecided [TBD]. Please refer to [LICENSE_NOTES.md](LICENSE_NOTES.md) for details regarding the framework license and dataset usage terms.
