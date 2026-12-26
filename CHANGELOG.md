# Changelog

All notable changes to the GraphSentinel project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.0] - Unreleased

### Added
- **Foundations, Ingestion & Schemas (Phases 0–3):** Canonical `AuthEvent` / `EntityRef` / enum schemas (`src/graphsentinel/schema/`), chunked LANL readers (`src/graphsentinel/ingestion/lanl/`), full-stream integrity validator (`scripts/validate_data.py`), frozen D4 chronological boundaries (`configs/data.yaml`), Red Team inspection/join tooling (`src/graphsentinel/evaluation/redteam_inspection.py`), and established architectural decision `A10` (`docs/Decision_Log.md`).
- **Behavioral Baselines & Leak-Free Evaluation (Phases 4–5.3):** 35-feature `StreamingBehavioralExtractor` (`src/graphsentinel/features/behavioral.py`), `FirstSeenEdge`, `IsolationForest`, and `OneClassSVM` baselines (`src/graphsentinel/models/`), deterministic `SortKey6` ranking tie-breaking, and `StreamingPartitionEvaluator` (`src/graphsentinel/evaluation/`).
- **Temporal Heterogeneous GNN Pipeline (Phases 6.1–6.5):** `TemporalGraphTracker`, causal CSR `HeteroNeighborSampler` with recursive midpoint splitting (`src/graphsentinel/graph/`), D4 training-only `EdgeFeatureStandardizer`, binary D4 `LogOn` event shard cache (`src/graphsentinel/training/stream_cache.py`), `HeteroGraphSAGE` and `HeteroGAT` (`GATv2Conv`) with 192D `TripartiteEventScoringHead`, and D4 Validation evaluation up through GATv2 Epoch 2.
- **Offline Inference Engine & 7-Command CLI (Phases 7.1–7.2):** `CheckpointPredictor`, `TemporalInferenceEngine`, `TopKAlertBuffer` (`src/graphsentinel/detection/inference.py`), and `graphsentinel` CLI (`validate`, `score`, `replay`, `alerts`, `status`, `explain`, `dashboard` in `src/graphsentinel/cli.py`) enforcing strict D4 Test `[1036800, 1296000)` blocking.
- **Causal Explainability & Candidate Attack Chains (Phase 7.3):** `CausalSubgraphExtractor`, `GATAttentionExtractor` (`score_invariance_verified` separated from `recomputed_score_parity_status="not_verified"`), replay coverage provenance (`coverage_verified` / `coverage_assumed` / `coverage_incomplete`), conservative low-confidence MITRE ATT&CK candidates (`T1078`, `T1021`), and `AttackChainReconstructor` (`correlative_candidate_only`, `is_confirmed_lateral_movement=false`).
- **Read-Only Local Analyst Dashboard & Synthetic Demo (Phase 7.4 Milestones 1–3):** Stdlib HTTP localhost server with Jinja2 autoescaping, CSP `script-src 'none'`, read-only `GET`/`HEAD` routes, deterministic SVG timelines/graphs, cross-artifact provenance warnings, persistent `SYNTHETIC DEMONSTRATION — NOT RESEARCH RESULTS` banner guard, and `scripts/run_synthetic_dashboard_demo.py`.
- **Packaging, Configuration Hygiene & Provenance (Phase 9.2):** Runtime/dev declarations and `[tool.setuptools.package-data]` in `pyproject.toml`, portable `requirements.txt` distinguished from host `requirements-lock.txt`, guarded `torch_geometric` version reporting in `collect_software_versions()`, and synchronized repository documentation.

### Deferred / Unimplemented Scope
- Multimodal `flows` / `proc` / `dns` model integration and `src/graphsentinel/fusion/__init__.py` late-fusion engine remain deferred (`auth`-only evaluated models).
- D4 Test partition `[1036800, 1296000)` remains intentionally unevaluated; GNN training is paused after GATv2 Epoch 2.
- Legacy stubs `scripts/replay.py`, `scripts/build_graphs.py`, and `src/graphsentinel/ingestion/lanl/redteam.py` remain superseded by `cli.py`, `training/stream_cache.py`, and `evaluation/redteam_inspection.py`.
