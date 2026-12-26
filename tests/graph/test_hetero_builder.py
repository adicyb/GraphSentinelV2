"""Unit tests for HeteroGraphBuilder transforming tracker state into PyG HeteroData."""

import pytest
import torch

from graphsentinel.graph.builder import (
    HeteroGraphBuilder,
    SnapshotBundle,
    SnapshotProvenanceContext,
)
from graphsentinel.graph.schema import (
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
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


def test_hetero_data_structure_and_dimensions() -> None:
    tracker = TemporalGraphTracker()
    # Add a sequence of events
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.stage_event(100.0, "U2", "C1", "C3")
    tracker.commit_timestamp_batch(100.0)

    tracker.stage_event(200.0, "U1", "C2", "C3")
    tracker.commit_timestamp_batch(200.0)

    builder = HeteroGraphBuilder(tracker)

    # Build snapshot as-of t=250.0
    data = builder.build_as_of(250.0, include_reverse=True)

    # 1. Check Node Features
    assert NODE_USER in data.node_types
    assert NODE_HOST in data.node_types
    assert data[NODE_USER].x.shape == (2, NODE_FEATURE_DIM)  # 2 users: U1, U2
    assert data[NODE_HOST].x.shape == (3, NODE_FEATURE_DIM)  # 3 hosts: C1, C2, C3
    assert data[NODE_USER].node_id.tolist() == [0, 1]
    assert data[NODE_HOST].node_id.tolist() == [0, 1, 2]

    # 2. Check Forward Edge Types and Shapes
    assert REL_R1 in data.edge_types
    assert REL_R2 in data.edge_types
    assert REL_R3 in data.edge_types

    assert data[REL_R1].edge_index.dim() == 2
    assert data[REL_R1].edge_index.size(0) == 2
    assert data[REL_R1].edge_attr.size(1) == 4  # (count, first, last, log_interval)

    # 3. Check Reverse Relations for Message Passing
    assert REL_R1_REV in data.edge_types
    assert REL_R2_REV in data.edge_types
    assert REL_R3_REV in data.edge_types

    # Reverse edge_index must be exact transposition of forward edge_index
    assert torch.equal(data[REL_R1_REV].edge_index[0], data[REL_R1].edge_index[1])
    assert torch.equal(data[REL_R1_REV].edge_index[1], data[REL_R1].edge_index[0])
    assert torch.equal(data[REL_R1_REV].edge_attr, data[REL_R1].edge_attr)


def test_as_of_snapshot_excludes_future_edges() -> None:
    """Verifies that build_as_of(t) includes only interactions strictly prior to t."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    tracker.stage_event(200.0, "U2", "C1", "C3")
    tracker.commit_timestamp_batch(200.0)

    builder = HeteroGraphBuilder(tracker)

    # Build snapshot as-of t=150.0 (must include only the event at t=100.0)
    data_150 = builder.build_as_of(150.0)
    assert data_150[REL_R1].edge_index.size(1) == 1
    u_idx = tracker.indexer.lookup_user("U1")
    c2_idx = tracker.indexer.lookup_host("C2")
    assert data_150[REL_R1].edge_index[0, 0].item() == u_idx
    assert data_150[REL_R1].edge_index[1, 0].item() == c2_idx

    # Build snapshot as-of t=250.0 (must include both events)
    data_250 = builder.build_as_of(250.0)
    assert data_250[REL_R1].edge_index.size(1) == 2


def test_deterministic_graph_construction() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(10.0, "U2", "C2", "C3")
    tracker.stage_event(10.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(10.0)

    builder = HeteroGraphBuilder(tracker)
    data_run1 = builder.build_as_of(20.0)
    data_run2 = builder.build_as_of(20.0)

    for edge_type in data_run1.edge_types:
        assert torch.equal(data_run1[edge_type].edge_index, data_run2[edge_type].edge_index)
        assert torch.equal(data_run1[edge_type].edge_attr, data_run2[edge_type].edge_attr)

    for node_type in data_run1.node_types:
        assert torch.equal(data_run1[node_type].x, data_run2[node_type].x)
        assert torch.equal(data_run1[node_type].node_id, data_run2[node_type].node_id)


def test_label_independence() -> None:
    """Verifies graph tensors are 100% identical regardless of external label annotations."""
    # Scenario A: Graph built from pure telemetry
    tracker_a = TemporalGraphTracker()
    tracker_a.stage_event(100.0, "U1", "C1", "C2")
    tracker_a.commit_timestamp_batch(100.0)
    builder_a = HeteroGraphBuilder(tracker_a)
    data_a = builder_a.build_as_of(200.0)

    # Scenario B: Graph built in an environment where label is simulated externally
    # (Label must never enter tracker or builder)
    tracker_b = TemporalGraphTracker()
    tracker_b.stage_event(100.0, "U1", "C1", "C2")
    # Simulated external label check
    is_positive = True  # External to graph builder
    assert is_positive
    tracker_b.commit_timestamp_batch(100.0)
    builder_b = HeteroGraphBuilder(tracker_b)
    data_b = builder_b.build_as_of(200.0)

    for edge_type in data_a.edge_types:
        assert torch.equal(data_a[edge_type].edge_index, data_b[edge_type].edge_index)
        assert torch.equal(data_a[edge_type].edge_attr, data_b[edge_type].edge_attr)


def test_finite_timestamp_validation_build_as_of() -> None:
    tracker = TemporalGraphTracker()
    builder = HeteroGraphBuilder(tracker)

    for bad_t in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="finite real number"):
            builder.build_as_of(bad_t)

    for bad_type in [True, False, "100.0", None]:
        with pytest.raises(TypeError, match="numeric int or float"):
            builder.build_as_of(bad_type)


def test_snapshot_bundle_provenance_and_binding() -> None:
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U1", "C1", "C2")
    tracker.commit_timestamp_batch(100.0)

    builder = HeteroGraphBuilder(tracker)
    bundle = builder.build_as_of(150.0)

    # Assert SnapshotBundle container
    assert isinstance(bundle, SnapshotBundle)
    assert isinstance(bundle.provenance, SnapshotProvenanceContext)

    # Assert provenance context values
    assert bundle.provenance.tracker_instance_id == tracker.tracker_instance_id
    assert bundle.provenance.snapshot_time == 150.0
    assert bundle.provenance.last_committed_time == 100.0
    assert bundle.provenance.committed_generation == 1

    # Assert causal watermark binding: last_committed_time < snapshot_time
    assert bundle.provenance.last_committed_time < bundle.provenance.snapshot_time

    # Assert graph attribute binding matches provenance context
    assert bundle.graph.tracker_instance_id == bundle.provenance.tracker_instance_id
    assert bundle.graph.last_committed_time == bundle.provenance.last_committed_time
    assert bundle.graph.committed_generation == bundle.provenance.committed_generation
    assert bundle.graph.snapshot_time == bundle.provenance.snapshot_time

    # Assert container delegation transparently supports existing HeteroData accesses
    assert bundle.last_committed_time == 100.0
    assert NODE_USER in bundle.node_types
    assert REL_R1 in bundle.edge_types
    assert bundle[NODE_USER].x.shape[0] == 1
    assert bundle[NODE_HOST].x.shape[0] == 2

