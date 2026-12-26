# GraphSentinel: Temporal Heterogeneous Graph Learning for Lateral Movement Detection and Attack-Chain Analysis in Enterprise Networks

**Documentation Index Status**: Synchronized (Final Title & Authentication-Only Scope Aligned)  
**Research Question**: *Can temporal heterogeneous graph learning improve the identification and ranking of suspicious authentication activity in enterprise networks, while supporting the reconstruction and analysis of potential lateral-movement attack chains?*  
**Core Contributions**: (1) Causal temporal heterogeneous graph learning (`GraphSAGE`, `GATv2`); (2) Event-level anomaly ranking via graph detection and behavioural baselines; (3) Temporal attack-chain reconstruction (`correlative_candidate_only`) and analyst-facing explanations with explicit evaluation limitations.  
*(Evaluated models consume authentication telemetry only; `flows`/`proc`/`dns` fusion is deferred; no GNN Test evaluation has been run.)*

---

## Documentation Structure & Authoritative Status

### 1. Project Overview & Specifications
- [README.md](../README.md): Active user quickstart, Final Title/Research Question/Contributions, `uv` installation instructions (`pyproject.toml` / `requirements.txt` vs `requirements-lock.txt`), implemented CLI/dashboard commands, and Validation reference results summary.
- [Reproducibility_Runbook.md](Reproducibility_Runbook.md): **Active Reproduction & Bundle Guide** — portable artifact bundle restoration, post-restoration validation, and full D4 Training/Validation reproduction steps.
- [Architecture.md](Architecture.md): **Synchronized Architecture** — layers from ingestion through Phase 7.4 dashboard, distinguishing implemented authentication-only A10 components from deferred `fusion/` / multimodal modules.
- [PRD.md](PRD.md): **Historical Phase 0–1 Product Vision (Annotated)** — original FR-01..FR-15 vision annotated with implemented authentication-only vs deferred status.
- [Design.md](Design.md): Canonical entity references (`EntityRef`), `AuthEvent` / telemetry models, dataset-relative timestamp rules, and string ports.

### 2. Frozen Experimental Protocols & Decisions
- [Decision_Log.md](Decision_Log.md): **Authoritative Governance Record** — frozen `A1–A10`, `E1–E4`, `D1–D8`, `L1`, `C1`, `B1`, plus open items `B2–B8`, `O2–O4` (`O1` resolved).
- [Evaluation_Protocol.md](Evaluation_Protocol.md): **Authoritative D4 Protocol** — frozen split boundaries, `L1`/`C1` rules, shortcut controls, `Recall@K` & `MRR` metrics, prohibition of PR-AUC/ROC-AUC/FPR and multi-hop ground-truth claims, plus realized Phase 5.3 / 6.4 / 6.5 Validation benchmarks.
- [Data_Dictionary.md](Data_Dictionary.md): Raw LANL telemetry formats (`auth`, `flows`, `proc`, `dns`, `redteam`).
- [GNN_Architecture_Design.md](GNN_Architecture_Design.md): **Historical Phase 3.3 Architecture Specification (Annotated)** — frozen A10 mathematical design of `HeteroGraphSAGE` and `HeteroGAT`, annotated with realized D4 runtime training/evaluation differences.

### 3. Roadmap, Contributions, Risks & Glossary
- [Phases.md](Phases.md): **Historical Phase 0–10 Roadmap + Realized Execution Mapping** detailing Phases 0–7.4 and deferred multimodal extensions.
- [Contribution_Register.md](Contribution_Register.md): **Final Approved Three Contributions** and Research Question mapped alongside observed D4 Validation evidence, limitations, and historical Phase 0–3 `N1–N6`/`H1–H4` traceability.
- [Risks.md](Risks.md): Hardware, memory (`14 GB RAM`, `RTX 3050 4 GB VRAM`), extreme class imbalance, and data-leakage risk controls.
- [Glossary.md](Glossary.md): Plain-language cybersecurity, D4 protocol metric (`Recall@K`, `MRR`), and graph-learning definitions aligned with implemented A10 `auth`-only scope.

---

## Operational Notes

- **Executable Entry Points:** Use `.venv/bin/graphsentinel [--format {text,json}] <subcommand>` (`validate`, `score`, `replay`, `alerts`, `status`, `explain`, `dashboard`) or `.venv/bin/python -m graphsentinel` for inference/explainability/dashboard, and scripts in `scripts/` (`artifact_bundle.py`, `build_d4_shards.py`, `fit_edge_standardizer.py`, `train_gnn.py`, `evaluate_gnn.py`, `train_baselines.py`, `evaluate.py`, `run_synthetic_dashboard_demo.py`) for artifact bundling, shard generation, training, Validation evaluation, and synthetic demonstration.
- **Custom Neighbor Sampler vs PyG C++ Extensions:** GraphSentinel relies on its deterministic causal CSR `HeteroNeighborSampler` (`src/graphsentinel/graph/`), so `pyg-lib` and `torch-sparse` are not required. The single skip in `tests/test_environment_smoke.py` (`test_pyg_neighbor_loader_cpu`) is expected when those optional wheels are absent.

## Architectural Diagrams (`docs/diagrams/`)
1. [system_architecture.md](diagrams/system_architecture.md) *(implemented auth-only system architecture + deferred fusion stub)*
2. [data_flow.md](diagrams/data_flow.md) *(implemented auth-only pipeline data flow; flows/proc validation-only)*
3. [pipeline_flow.md](diagrams/pipeline_flow.md) *(step-by-step realized auth-only workflow through Ph 7.4)*
4. [graph_schema.md](diagrams/graph_schema.md) *(realized A10 USER/HOST schema vs deferred PROCESS/SERVICE)*
5. [evaluation_protocol_flow.md](diagrams/evaluation_protocol_flow.md) *(D4 Train/Val executed; Test quarantined)*
6. [fusion_design.md](diagrams/fusion_design.md) *(deferred / not implemented multimodal design reference)*
7. [module_dependency.md](diagrams/module_dependency.md) *(decoupled source package dependencies; fusion stub unused)*
8. [roadmap.md](diagrams/roadmap.md) *(historical Phase 0–10 gates mapped to realized/deferred outcomes)*
