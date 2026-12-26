"""Temporal training pipeline and reproducible GNN training engine for GraphSentinel.

Implements Phase 4.3 and Phase 4.4 under Architectural Decision A10 and Methodological Decision D4:
- Deterministic, causal, streaming data iteration over training authentication events.
- Observed anchor event extraction and sampled-unobserved negative candidate generation.
- Causal k-hop neighborhood sampling and local node index remapping.
- Aligned batch collation natively compatible with HeteroGraphSAGE and HeteroGAT.
- Zero-label isolation: strictly no access to Red Team evaluation labels.
- Standardizer fitting driver using deterministic training-only subgraphs.
- Shared, reproducible GNN training engine with optimizer/scheduler, gradient accumulation,
  checkpointing, resource monitoring, and alert-budget validation.
"""

from __future__ import annotations

from graphsentinel.training.anchors import AnchorExtractor, TrainingAnchor
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    CheckpointManager,
    GNNCheckpoint,
)
from graphsentinel.training.collator import (
    TemporalBatchCollator,
    TemporalTrainingBatch,
    extract_batch_node_embeddings,
)
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import (
    GNNTrainingEngine,
    TrainingRunResult,
)
from graphsentinel.training.fit_standardizer import (
    StandardizerFitConfig,
    StandardizerFitResult,
    compute_stratified_sample_indices,
    count_training_logon_events,
    fit_standardizer_from_stream,
)
from graphsentinel.training.logger import TrainingLogger
from graphsentinel.training.negatives import TrainingNegativeGenerator
from graphsentinel.training.optimizer import OptimizerManager
from graphsentinel.training.pipeline import (
    PipelineConfig,
    TemporalTrainingDataPipeline,
)
from graphsentinel.training.reproducibility import (
    SeedState,
    capture_rng_state,
    get_environment_provenance,
    restore_rng_state,
    set_seed,
)
from graphsentinel.training.resources import (
    MemorySnapshot,
    ResourceMonitor,
)
from graphsentinel.training.stream import (
    ChronologicalEventIterator,
    StreamMetrics,
)
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    ShardBuildSummary,
    build_d4_event_shards,
)
from graphsentinel.training.telemetry import PipelineTelemetry
from graphsentinel.training.validator import (
    ValidationEvaluator,
    ValidationResult,
)

__all__ = [
    "AnchorExtractor",
    "BinaryEventBatchIterator",
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointManager",
    "ChronologicalEventIterator",
    "GNNCheckpoint",
    "GNNTrainingEngine",
    "MemorySnapshot",
    "OptimizerManager",
    "PipelineConfig",
    "PipelineTelemetry",
    "ResourceMonitor",
    "SeedState",
    "ShardBuildSummary",
    "StandardizerFitConfig",
    "StandardizerFitResult",
    "StreamMetrics",
    "SUPPORTED_SCHEMA_VERSIONS",
    "TemporalBatchCollator",
    "TemporalTrainingBatch",
    "TemporalTrainingDataPipeline",
    "TrainingAnchor",
    "TrainingConfig",
    "TrainingLogger",
    "TrainingNegativeGenerator",
    "TrainingRunResult",
    "ValidationEvaluator",
    "ValidationResult",
    "build_d4_event_shards",
    "capture_rng_state",
    "compute_stratified_sample_indices",
    "count_training_logon_events",
    "extract_batch_node_embeddings",
    "fit_standardizer_from_stream",
    "get_environment_provenance",
    "restore_rng_state",
    "set_seed",
]
