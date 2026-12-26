"""Unit tests for heterogeneous graph views, homogeneous conversions, and R1S contexts.

Implements and validates the Step 3.2.1 view specifications and Decision A10 test suite:
- test_r3_view_hetero_isolation
- test_r3_view_homogeneous_conversion
- test_r1_view_bipartite_structure
- test_full_hetero_view_integrity
- test_r1s_context_tripartite_extraction
- test_scoring_context_decoupled_from_edge_attributes
- test_r1s_context_rejects_negative_entity_ids
- test_cold_start_ids_receive_zero_features
- test_non_integer_entity_ids_rejected
- test_source_graph_immutability
- test_views_empty_and_cold_start_handling
"""

import pytest
import torch
from torch_geometric.data import Data, HeteroData

from graphsentinel.graph.builder import HeteroGraphBuilder, SnapshotBundle
from graphsentinel.graph.schema import (
    ALL_RELATIONS,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
    REL_R1,
    REL_R1_REV,
    REL_R2,
    REL_R2_REV,
    REL_R3,
    REL_R3_REV,
)
from graphsentinel.graph.temporal_tracker import EventGraphContext, TemporalGraphTracker
from graphsentinel.graph.views import (
    EventAuxiliaryAttributes,
    R1SContext,
    R1SContextBatch,
    _safe_gather_node_features,
    get_event_auxiliary_attributes,
    get_full_hetero_view,
    get_r1_view,
    get_r1s_context,
    get_r3_view,
    hetero_to_homogeneous_r3,
)


@pytest.fixture
def populated_tracker_and_bundle() -> tuple[TemporalGraphTracker, SnapshotBundle]:
    """Fixture producing a tracker with committed events and a SnapshotBundle snapshot."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.stage_event(100.0, "U2", "C1", "C3")
    tracker.commit_timestamp_batch(100.0)

    tracker.stage_event(200.0, "U1", "C2", "C3")
    tracker.commit_timestamp_batch(200.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(250.0, include_reverse=True)
    return tracker, bundle


def test_r3_view_hetero_isolation(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts get_r3_view retains only HOST nodes and REL_R3 / REL_R3_REV relations."""
    _, bundle = populated_tracker_and_bundle
    r3_view = get_r3_view(bundle)

    assert isinstance(r3_view, HeteroData)

    # 1. Node type isolation: strictly HOST, no USER
    assert NODE_HOST in r3_view.node_types
    assert NODE_USER not in r3_view.node_types
    assert len(r3_view.node_types) == 1

    # 2. Relation isolation: strictly R3 and R3_REV
    assert REL_R3 in r3_view.edge_types
    assert REL_R3_REV in r3_view.edge_types
    assert REL_R1 not in r3_view.edge_types
    assert REL_R1_REV not in r3_view.edge_types
    assert REL_R2 not in r3_view.edge_types
    assert REL_R2_REV not in r3_view.edge_types
    assert len(r3_view.edge_types) == 2

    # 3. Content parity with source graph
    assert torch.equal(r3_view[NODE_HOST].x, bundle.graph[NODE_HOST].x)
    assert torch.equal(r3_view[REL_R3].edge_index, bundle.graph[REL_R3].edge_index)
    assert torch.equal(r3_view[REL_R3].edge_attr, bundle.graph[REL_R3].edge_attr)
    assert torch.equal(r3_view[REL_R3_REV].edge_index, bundle.graph[REL_R3_REV].edge_index)
    assert torch.equal(r3_view[REL_R3_REV].edge_attr, bundle.graph[REL_R3_REV].edge_attr)

    # 4. Provenance metadata preserved
    assert r3_view.snapshot_time == bundle.provenance.snapshot_time
    assert r3_view.tracker_instance_id == bundle.provenance.tracker_instance_id
    assert r3_view.last_committed_time == bundle.provenance.last_committed_time
    assert r3_view.committed_generation == bundle.provenance.committed_generation


def test_r3_view_homogeneous_conversion(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts hetero_to_homogeneous_r3 produces valid PyG Data with unified tensors."""
    _, bundle = populated_tracker_and_bundle
    r3_view = get_r3_view(bundle)

    # Test conversion with unified forward and reverse edges (default)
    homo = hetero_to_homogeneous_r3(r3_view, include_reverse=True)
    assert isinstance(homo, Data)

    # Node attributes
    assert homo.num_nodes == r3_view[NODE_HOST].x.size(0)
    assert torch.equal(homo.x, r3_view[NODE_HOST].x)
    assert homo.x.dim() == 2
    assert homo.x.size(1) == NODE_FEATURE_DIM

    # Unified edge attributes (forward + reverse)
    expected_num_edges = (
        r3_view[REL_R3].edge_index.size(1) + r3_view[REL_R3_REV].edge_index.size(1)
    )
    assert homo.edge_index.dim() == 2
    assert homo.edge_index.size(0) == 2
    assert homo.edge_index.size(1) == expected_num_edges
    assert homo.edge_attr.size(0) == expected_num_edges
    assert homo.edge_attr.size(1) == EDGE_FEATURE_DIM
    assert homo.edge_type.size(0) == expected_num_edges

    # Test conversion with forward edges only
    homo_fwd = hetero_to_homogeneous_r3(r3_view, include_reverse=False)
    assert homo_fwd.edge_index.size(1) == r3_view[REL_R3].edge_index.size(1)
    assert torch.equal(homo_fwd.edge_index, r3_view[REL_R3].edge_index)

    # Metadata preserved
    assert homo.snapshot_time == bundle.provenance.snapshot_time
    assert homo.tracker_instance_id == bundle.provenance.tracker_instance_id


def test_r1_view_bipartite_structure(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts get_r1_view retains USER and HOST node types and only REL_R1 / REL_R1_REV."""
    _, bundle = populated_tracker_and_bundle
    r1_view = get_r1_view(bundle)

    assert isinstance(r1_view, HeteroData)

    # Node types: both USER and HOST must be present
    assert NODE_USER in r1_view.node_types
    assert NODE_HOST in r1_view.node_types
    assert len(r1_view.node_types) == 2

    # Relation types: only R1 and R1_REV
    assert REL_R1 in r1_view.edge_types
    assert REL_R1_REV in r1_view.edge_types
    assert REL_R2 not in r1_view.edge_types
    assert REL_R2_REV not in r1_view.edge_types
    assert REL_R3 not in r1_view.edge_types
    assert REL_R3_REV not in r1_view.edge_types
    assert len(r1_view.edge_types) == 2

    # Tensor parity
    assert torch.equal(r1_view[NODE_USER].x, bundle.graph[NODE_USER].x)
    assert torch.equal(r1_view[NODE_HOST].x, bundle.graph[NODE_HOST].x)
    assert torch.equal(r1_view[REL_R1].edge_index, bundle.graph[REL_R1].edge_index)
    assert torch.equal(r1_view[REL_R1].edge_attr, bundle.graph[REL_R1].edge_attr)


def test_full_hetero_view_integrity(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts get_full_hetero_view contains all 6 forward and reverse relations."""
    _, bundle = populated_tracker_and_bundle
    full_view = get_full_hetero_view(bundle)

    assert isinstance(full_view, HeteroData)

    # Both node types
    assert NODE_USER in full_view.node_types
    assert NODE_HOST in full_view.node_types

    # All six relations present
    for rel in ALL_RELATIONS:
        assert rel in full_view.edge_types
        assert torch.equal(full_view[rel].edge_index, bundle.graph[rel].edge_index)
        assert torch.equal(full_view[rel].edge_attr, bundle.graph[rel].edge_attr)


def test_r1s_context_tripartite_extraction(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts tripartite (X_u, X_s, X_d) extraction strictly matches Decision A10."""
    tracker, bundle = populated_tracker_and_bundle

    # Query two events at t=250.0
    ctx1 = tracker.query_event_context(250.0, "U1", "C1", "C2")
    ctx2 = tracker.query_event_context(250.0, "U2", "C1", "C3")

    r1s_batch = get_r1s_context(bundle, [ctx1, ctx2])

    assert isinstance(r1s_batch, R1SContextBatch)
    assert isinstance(r1s_batch, R1SContext)

    # Check batch shapes: B = 2
    assert r1s_batch.user_ids.shape == (2,)
    assert r1s_batch.src_host_ids.shape == (2,)
    assert r1s_batch.dst_host_ids.shape == (2,)

    assert r1s_batch.user_feats.shape == (2, NODE_FEATURE_DIM)
    assert r1s_batch.src_host_feats.shape == (2, NODE_FEATURE_DIM)
    assert r1s_batch.dst_host_feats.shape == (2, NODE_FEATURE_DIM)

    # Verify tensor parity against snapshot node features
    assert torch.equal(r1s_batch.user_feats[0], bundle.graph[NODE_USER].x[ctx1.user_id])
    assert torch.equal(r1s_batch.src_host_feats[0], bundle.graph[NODE_HOST].x[ctx1.src_host_id])
    assert torch.equal(r1s_batch.dst_host_feats[0], bundle.graph[NODE_HOST].x[ctx1.dst_host_id])

    assert torch.equal(r1s_batch.user_feats[1], bundle.graph[NODE_USER].x[ctx2.user_id])
    assert torch.equal(r1s_batch.src_host_feats[1], bundle.graph[NODE_HOST].x[ctx2.src_host_id])
    assert torch.equal(r1s_batch.dst_host_feats[1], bundle.graph[NODE_HOST].x[ctx2.dst_host_id])

    # Verify property aliases
    assert torch.equal(r1s_batch.user_features, r1s_batch.user_feats)
    assert torch.equal(r1s_batch.src_host_features, r1s_batch.src_host_feats)
    assert torch.equal(r1s_batch.dst_host_features, r1s_batch.dst_host_feats)
    assert torch.equal(r1s_batch.user_indices, r1s_batch.user_ids)
    assert torch.equal(r1s_batch.src_host_indices, r1s_batch.src_host_ids)
    assert torch.equal(r1s_batch.dst_host_indices, r1s_batch.dst_host_ids)


def test_scoring_context_decoupled_from_edge_attributes(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts R1SContextBatch has NO edge attribute fields per Decision A10.

    Decision A10 enforces S(e) = f(h_user, h_src_host, h_dst_host).
    Historical edge attributes remain in the underlying graph snapshot for GNN
    message-passing, but are decoupled from the scoring context batch.
    """
    tracker, bundle = populated_tracker_and_bundle
    ctx1 = tracker.query_event_context(250.0, "U1", "C1", "C2")
    ctx2 = tracker.query_event_context(250.0, "U2", "C1", "C3")

    r1s_batch = get_r1s_context(bundle, [ctx1, ctx2])

    # 1. R1SContextBatch has NO historical edge-attribute fields
    assert not hasattr(r1s_batch, "r1_attrs")
    assert not hasattr(r1s_batch, "r2_attrs")
    assert not hasattr(r1s_batch, "r3_attrs")
    assert not hasattr(r1s_batch, "r1_edge_attrs")
    assert not hasattr(r1s_batch, "r2_edge_attrs")
    assert not hasattr(r1s_batch, "r3_edge_attrs")

    # 2. Historical graph edge attributes remain intact on the underlying snapshot
    assert REL_R1 in bundle.graph.edge_types
    assert bundle.graph[REL_R1].edge_attr.size(0) > 0
    assert bundle.graph[REL_R1].edge_attr.size(1) == EDGE_FEATURE_DIM

    # 3. Auxiliary edge attributes available via EventAuxiliaryAttributes for diagnostics
    aux = get_event_auxiliary_attributes([ctx1, ctx2])
    assert isinstance(aux, EventAuxiliaryAttributes)
    assert aux.r1_attrs.shape == (2, EDGE_FEATURE_DIM)
    assert aux.r2_attrs.shape == (2, EDGE_FEATURE_DIM)
    assert aux.r3_attrs.shape == (2, EDGE_FEATURE_DIM)
    assert torch.allclose(aux.r1_attrs[0], torch.tensor(ctx1.r1_attrs, dtype=torch.float32))
    assert torch.allclose(aux.r2_attrs[0], torch.tensor(ctx1.r2_attrs, dtype=torch.float32))
    assert torch.allclose(aux.r3_attrs[0], torch.tensor(ctx1.r3_attrs, dtype=torch.float32))


def test_r1s_context_rejects_negative_entity_ids(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts get_r1s_context raises ValueError if any entity ID is negative."""
    _, bundle = populated_tracker_and_bundle

    # Negative user_id
    bad_user_ctx = EventGraphContext(
        timestamp=250.0,
        user_id=-1,
        src_host_id=0,
        dst_host_id=1,
        user_name="U_BAD",
        src_host_name="C1",
        dst_host_name="C2",
        r1_attrs=(1, 100.0, 100.0, 0.0),
        r2_attrs=(1, 100.0, 100.0, 0.0),
        r3_attrs=(1, 100.0, 100.0, 0.0),
        r1_is_historical=True,
        r2_is_historical=True,
        r3_is_historical=True,
        user_novel_vs_training=False,
        src_host_novel_vs_training=False,
        dst_host_novel_vs_training=False,
    )
    with pytest.raises(ValueError, match="Entity IDs must be non-negative integers"):
        get_r1s_context(bundle, [bad_user_ctx])

    # Negative src_host_id
    bad_src_ctx = EventGraphContext(
        timestamp=250.0,
        user_id=0,
        src_host_id=-3,
        dst_host_id=1,
        user_name="U1",
        src_host_name="C_BAD",
        dst_host_name="C2",
        r1_attrs=(1, 100.0, 100.0, 0.0),
        r2_attrs=(1, 100.0, 100.0, 0.0),
        r3_attrs=(1, 100.0, 100.0, 0.0),
        r1_is_historical=True,
        r2_is_historical=True,
        r3_is_historical=True,
        user_novel_vs_training=False,
        src_host_novel_vs_training=False,
        dst_host_novel_vs_training=False,
    )
    with pytest.raises(ValueError, match="Entity IDs must be non-negative integers"):
        get_r1s_context(bundle, [bad_src_ctx])

    # Negative dst_host_id
    bad_dst_ctx = EventGraphContext(
        timestamp=250.0,
        user_id=0,
        src_host_id=1,
        dst_host_id=-99,
        user_name="U1",
        src_host_name="C1",
        dst_host_name="C_BAD",
        r1_attrs=(1, 100.0, 100.0, 0.0),
        r2_attrs=(1, 100.0, 100.0, 0.0),
        r3_attrs=(1, 100.0, 100.0, 0.0),
        r1_is_historical=True,
        r2_is_historical=True,
        r3_is_historical=True,
        user_novel_vs_training=False,
        src_host_novel_vs_training=False,
        dst_host_novel_vs_training=False,
    )
    with pytest.raises(ValueError, match="Entity IDs must be non-negative integers"):
        get_r1s_context(bundle, [bad_dst_ctx])


def test_cold_start_ids_receive_zero_features(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Asserts legitimate cold-start IDs (>= snapshot num_nodes) receive zero feature vectors."""
    _, bundle = populated_tracker_and_bundle
    num_snapshot_users = bundle.graph[NODE_USER].x.size(0)
    num_snapshot_hosts = bundle.graph[NODE_HOST].x.size(0)

    # Valid non-negative cold-start IDs outside the snapshot's observed node range
    cold_user_id = num_snapshot_users + 5
    cold_host_id = num_snapshot_hosts + 10

    cold_ctx = EventGraphContext(
        timestamp=300.0,
        user_id=cold_user_id,
        src_host_id=cold_host_id,
        dst_host_id=0,  # Observed host in snapshot
        user_name="U_COLD",
        src_host_name="C_COLD",
        dst_host_name="C1",
        r1_attrs=(0, 0.0, 0.0, 0.0),
        r2_attrs=(0, 0.0, 0.0, 0.0),
        r3_attrs=(0, 0.0, 0.0, 0.0),
        r1_is_historical=False,
        r2_is_historical=False,
        r3_is_historical=False,
        user_novel_vs_training=True,
        src_host_novel_vs_training=True,
        dst_host_novel_vs_training=False,
    )

    batch = get_r1s_context(bundle, [cold_ctx])
    assert torch.equal(batch.user_feats[0], torch.zeros(NODE_FEATURE_DIM, dtype=torch.float32))
    assert torch.equal(batch.src_host_feats[0], torch.zeros(NODE_FEATURE_DIM, dtype=torch.float32))
    # dst_host_id=0 was observed, so its features match snapshot
    assert torch.equal(batch.dst_host_feats[0], bundle.graph[NODE_HOST].x[0])


def test_non_integer_entity_ids_rejected() -> None:
    """Asserts _safe_gather_node_features raises TypeError on non-integer ID tensors."""
    node_x = torch.zeros((5, NODE_FEATURE_DIM), dtype=torch.float32)

    # Floating point IDs
    float_ids = torch.tensor([1.0, 2.5], dtype=torch.float32)
    with pytest.raises(TypeError, match="Entity IDs must be an integer tensor"):
        _safe_gather_node_features(node_x, float_ids, NODE_FEATURE_DIM, "cpu")

    # Double precision float IDs
    double_ids = torch.tensor([0.0, 1.0], dtype=torch.float64)
    with pytest.raises(TypeError, match="Entity IDs must be an integer tensor"):
        _safe_gather_node_features(node_x, double_ids, NODE_FEATURE_DIM, "cpu")

    # Boolean IDs
    bool_ids = torch.tensor([True, False], dtype=torch.bool)
    with pytest.raises(TypeError, match="Entity IDs must be an integer tensor"):
        _safe_gather_node_features(node_x, bool_ids, NODE_FEATURE_DIM, "cpu")


def test_supported_integer_types_indexing_correctness() -> None:
    """Asserts _safe_gather_node_features correctly indexes with all supported integer dtypes."""
    node_x = torch.arange(20, dtype=torch.float32).view(5, 4)

    for dt in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        ids = torch.tensor([1, 3], dtype=dt)
        out = _safe_gather_node_features(node_x, ids, 4, "cpu")
        assert out.shape == (2, 4)
        assert torch.equal(out[0], node_x[1])
        assert torch.equal(out[1], node_x[3])

        # Test with cold-start entity (id >= 5)
        cold_ids = torch.tensor([2, 8], dtype=dt)
        cold_out = _safe_gather_node_features(node_x, cold_ids, 4, "cpu")
        assert cold_out.shape == (2, 4)
        assert torch.equal(cold_out[0], node_x[2])
        assert torch.equal(cold_out[1], torch.zeros(4, dtype=torch.float32))


def test_source_graph_immutability(
    populated_tracker_and_bundle: tuple[TemporalGraphTracker, SnapshotBundle],
) -> None:
    """Verifies that view operations leave source graph tensors 100% bitwise unchanged."""
    tracker, bundle = populated_tracker_and_bundle

    # Snapshot source tensors before operations
    orig_user_x = bundle.graph[NODE_USER].x.clone()
    orig_host_x = bundle.graph[NODE_HOST].x.clone()
    orig_r1_idx = bundle.graph[REL_R1].edge_index.clone()
    orig_r1_attr = bundle.graph[REL_R1].edge_attr.clone()
    orig_r3_idx = bundle.graph[REL_R3].edge_index.clone()
    orig_r3_attr = bundle.graph[REL_R3].edge_attr.clone()

    orig_prov_time = bundle.provenance.snapshot_time
    orig_prov_watermark = bundle.provenance.last_committed_time
    orig_prov_gen = bundle.provenance.committed_generation
    orig_prov_id = bundle.provenance.tracker_instance_id

    # Execute all view projections
    r3_view = get_r3_view(bundle)
    r1_view = get_r1_view(bundle)
    full_view = get_full_hetero_view(bundle)
    homo = hetero_to_homogeneous_r3(r3_view)

    ctx = tracker.query_event_context(250.0, "U1", "C1", "C2")
    _ = get_r1s_context(bundle, [ctx])

    # Mutate views deliberately to verify deep decoupling
    r3_view[NODE_HOST].x += 10.0
    r1_view[NODE_USER].x += 20.0
    full_view[REL_R1].edge_index += 5
    homo.x += 30.0

    # Assert source graph tensors remained bitwise identical
    assert torch.equal(bundle.graph[NODE_USER].x, orig_user_x)
    assert torch.equal(bundle.graph[NODE_HOST].x, orig_host_x)
    assert torch.equal(bundle.graph[REL_R1].edge_index, orig_r1_idx)
    assert torch.equal(bundle.graph[REL_R1].edge_attr, orig_r1_attr)
    assert torch.equal(bundle.graph[REL_R3].edge_index, orig_r3_idx)
    assert torch.equal(bundle.graph[REL_R3].edge_attr, orig_r3_attr)

    # Assert provenance metadata remained unchanged
    assert bundle.provenance.snapshot_time == orig_prov_time
    assert bundle.provenance.last_committed_time == orig_prov_watermark
    assert bundle.provenance.committed_generation == orig_prov_gen
    assert bundle.provenance.tracker_instance_id == orig_prov_id


def test_views_empty_and_cold_start_handling() -> None:
    """Verifies views handle empty event lists and cold-start entities gracefully."""
    tracker = TemporalGraphTracker()
    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(10.0)

    # 1. Empty events list in get_r1s_context
    r1s_empty = get_r1s_context(bundle, [])
    assert r1s_empty.user_ids.shape == (0,)
    assert r1s_empty.src_host_ids.shape == (0,)
    assert r1s_empty.dst_host_ids.shape == (0,)
    assert r1s_empty.user_feats.shape == (0, NODE_FEATURE_DIM)
    assert r1s_empty.src_host_feats.shape == (0, NODE_FEATURE_DIM)
    assert r1s_empty.dst_host_feats.shape == (0, NODE_FEATURE_DIM)
    assert not hasattr(r1s_empty, "r1_attrs")

    # 2. Cold-start entity unseen at snapshot time receives zero feature vector
    # Stage event at t=100.0 (later than snapshot as-of t=10.0)
    tracker.stage_event(100.0, "U_NEW", "C_NEW1", "C_NEW2")
    ctx_cold = tracker.query_event_context(100.0, "U_NEW", "C_NEW1", "C_NEW2")

    r1s_cold = get_r1s_context(bundle, [ctx_cold])
    assert r1s_cold.user_feats.shape == (1, NODE_FEATURE_DIM)
    assert torch.equal(
        r1s_cold.user_feats[0],
        torch.zeros(NODE_FEATURE_DIM, dtype=torch.float32),
    )
    assert torch.equal(
        r1s_cold.src_host_feats[0],
        torch.zeros(NODE_FEATURE_DIM, dtype=torch.float32),
    )

    # 3. Homogeneous conversion on empty R3 view
    r3_empty = get_r3_view(bundle)
    homo_empty = hetero_to_homogeneous_r3(r3_empty)
    assert homo_empty.edge_index.size(1) == 0
    assert homo_empty.edge_attr.size(0) == 0
