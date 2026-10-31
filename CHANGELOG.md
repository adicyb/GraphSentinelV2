# Changelog

All notable changes to the GraphSentinel project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.0] - Unreleased

### Added
- Initial project structure skeleton across ingestion, schema, features, graph, detection, models, fusion, attack chain, evaluation, explainability, dashboard, and utils modules.
- Complete foundational documentation set: PRD, Architecture, Design, Phases, Data Dictionary, Evaluation Protocol, Contribution Register, Decision Log, Risks, and Glossary.
- System architecture and pipeline Mermaid diagrams in `docs/diagrams/`.
- Configuration schemas (`default.yaml`, `data.yaml`, `features.yaml`, `models.yaml`) with unpinned placeholders.
- Pipeline execution script stubs raising `NotImplementedError`.
- Structural verification test suite `tests/test_project_structure.py`.
- Git configuration, ignore rules, and contribution standards.
