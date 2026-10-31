# GraphSentinel Documentation Index

**Status**: DRAFT v0.1  
**Purpose**: Provide an organized index, navigation guide, and architectural reference for all technical specifications, design documents, and diagrams in the GraphSentinel framework.

---

## Documentation Structure

GraphSentinel's design and research specifications are organized across the following core documents:

### 1. Requirements and Architecture
- [PRD.md](PRD.md): Product Requirements Document defining user personas, functional requirements (FR-01 through FR-15), non-functional constraints, and project scope.
- [Architecture.md](Architecture.md): System architecture detailing the layered component responsibilities, distinction between offline prototypes and operational deployments, and embedded architecture diagrams.
- [Design.md](Design.md): System design specification establishing canonical entity models (`EntityRef`), `SecurityEvent` definitions, dataset-relative timestamp policies, string port rules, and missing-modality handling.

### 2. Operational and Experimental Protocols
- [Phases.md](Phases.md): Phased execution roadmap from Phase 0 (Environment Audit) through Phase 10 (CLI Replay and Final Reporting), detailing deliverables and exit gates without calendar date commitments.
- [Data_Dictionary.md](Data_Dictionary.md): Comprehensive schema dictionary for raw telemetry streams (`auth`, `flows`, `proc`, `redteam`) with verification flags.
- [Evaluation_Protocol.md](Evaluation_Protocol.md): Leak-free chronological evaluation protocol, primary and secondary evaluation units, label-matching criteria, PR-AUC metrics, hop index / detection latency, and modality ablations.

### 3. Scientific Governance and Risk Management
- [Contribution_Register.md](Contribution_Register.md): Register of intended scientific claims (N1 through N6), required empirical evidence, and hypothesis mapping (H1 through H4).
- [Decision_Log.md](Decision_Log.md): Architectural decision record tracking established decisions (A1 through A9) and open methodological decisions (B1 through B9).
- [Risks.md](Risks.md): Technical risk assessment and mitigation matrix covering memory exhaustion, GPU VRAM limits, class imbalance, and data leakage.
- [Glossary.md](Glossary.md): Non-expert, plain-language definitions of key cybersecurity, graph learning, and machine learning concepts.

---

## Architectural Diagrams (`docs/diagrams/`)
The `docs/diagrams/` directory contains standalone, rendered Mermaid diagrams illustrating key system facets:
1. [system_architecture.md](diagrams/system_architecture.md): Layered architecture with isolated Red Team evaluation path.
2. [data_flow.md](diagrams/data_flow.md): File-level data ingestion, normalization, and evaluation flow.
3. [pipeline_flow.md](diagrams/pipeline_flow.md): 10-step end-to-end processing pipeline.
4. [graph_schema.md](diagrams/graph_schema.md): Heterogeneous entity-relation graph schema.
5. [evaluation_protocol_flow.md](diagrams/evaluation_protocol_flow.md): Chronological train/validation/test evaluation protocol.
6. [fusion_design.md](diagrams/fusion_design.md): Multimodal evidence fusion engine design.
7. [module_dependency.md](diagrams/module_dependency.md): Allowed cross-package dependency hierarchy.
8. [roadmap.md](diagrams/roadmap.md): Milestone and phase-gated execution roadmap.
