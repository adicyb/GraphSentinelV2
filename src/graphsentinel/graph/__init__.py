"""Heterogeneous temporal graph construction, snapshotting, and PyG data converters.

Implements Architectural Decision A10 and Phase 3 Step 3.1:
- Canonical schema for USER and HOST entities.
- Typed directed forward and explicit reverse relations.
- Inductive dual-vocabulary entity indexing.
- As-of causal edge attribute history tracking.
- Atomic timestamp-batch graph tracking.
- Heterogeneous PyG HeteroData snapshot builder.
"""

from graphsentinel.graph.builder import (
    HeteroGraphBuilder,
    SnapshotBundle,
    SnapshotProvenanceContext,
)
from graphsentinel.graph.edge_history import AsOfEdgeHistory
from graphsentinel.graph.entity_index import EntityIndexer, EntityNamespace
from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeBatch,
    NegativeSampler,
    NegativeSamplerMetrics,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.sampler import (
    CausalNeighborSubgraph,
    HeteroNeighborSampler,
    NeighborSamplerMetrics,
    NeighborSamplingStrategy,
    SubgraphSizeLimitError,
    count_subgraph_edges,
    count_subgraph_nodes,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    ATTR_FIRST_SEEN_TIME,
    ATTR_LAST_SEEN_TIME,
    ATTR_LOG_INTERVAL,
    ATTR_RECURRENCE_COUNT,
    EDGE_ATTR_NAMES,
    EDGE_FEATURE_DIM,
    FORWARD_RELATIONS,
    HOST_FEATURE_NAMES,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_TYPES,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
    REVERSE_RELATION_MAP,
    REVERSE_RELATIONS,
    USER_FEATURE_NAMES,
)
from graphsentinel.graph.temporal_tracker import (
    EventGraphContext,
    TemporalGraphTracker,
    validate_finite_timestamp,
)
from graphsentinel.graph.views import (
    EventAuxiliaryAttributes,
    R1SContext,
    R1SContextBatch,
    get_event_auxiliary_attributes,
    get_full_hetero_view,
    get_r1_view,
    get_r1s_context,
    get_r3_view,
    hetero_to_homogeneous_r3,
)

__all__ = [
    "ALL_RELATIONS",
    "ATTR_FIRST_SEEN_TIME",
    "ATTR_LAST_SEEN_TIME",
    "ATTR_LOG_INTERVAL",
    "ATTR_RECURRENCE_COUNT",
    "AsOfEdgeHistory",
    "CausalNeighborSubgraph",
    "CorruptionMode",
    "EDGE_ATTR_NAMES",
    "EDGE_FEATURE_DIM",
    "EntityIndexer",
    "EntityNamespace",
    "EventAuxiliaryAttributes",
    "EventGraphContext",
    "FORWARD_RELATIONS",
    "HOST_FEATURE_NAMES",
    "HeteroGraphBuilder",
    "HeteroNeighborSampler",
    "NODE_FEATURE_DIM",
    "NODE_HOST",
    "NODE_TYPES",
    "NODE_USER",
    "NegativeBatch",
    "NegativeSampler",
    "NegativeSamplerMetrics",
    "NegativeSamplingStrategy",
    "NeighborSamplerMetrics",
    "NeighborSamplingStrategy",
    "R1SContext",
    "R1SContextBatch",
    "REL_R1",
    "REL_R1_REV",
    "REL_R2",
    "REL_R2_REV",
    "REL_R3",
    "REL_R3_REV",
    "REVERSE_RELATIONS",
    "REVERSE_RELATION_MAP",
    "SnapshotBundle",
    "SnapshotProvenanceContext",
    "SubgraphSizeLimitError",
    "TemporalGraphTracker",
    "USER_FEATURE_NAMES",
    "count_subgraph_edges",
    "count_subgraph_nodes",
    "get_event_auxiliary_attributes",
    "get_full_hetero_view",
    "get_r1_view",
    "get_r1s_context",
    "get_r3_view",
    "hetero_to_homogeneous_r3",
    "sample_subbatches_with_midpoint_split",
    "validate_finite_timestamp",
]
