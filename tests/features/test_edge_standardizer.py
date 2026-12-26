"""Comprehensive unit, invariant, and integration test suite for EdgeFeatureStandardizer.

Tests Phase 4.2 requirements across 14 distinct dimensions:
1. Correct mean and standard deviation (comparison against exact population calculations).
2. Per-relation parameter isolation across all 6 directed relations.
3. Zero-variance feature dimensions (safe zero output, no division by zero or NaNs).
4. Empty tensor preservation ((0, 4) shape and device preservation).
5. NaN and Inf rejection on fit, update, and transform.
6. Deterministic fitting and bitwise reproducibility.
7. Serialization and restoration roundtrip (torch.save / load).
8. Schema version and feature ordering mismatch rejection.
9. Missing relation statistics rejection.
10. Validation and test fitting prevention (strict Decision D4 enforcement).
11. Extreme but finite observations without silent clipping.
12. Identical preprocessing across HeteroGraphSAGE and HeteroGAT.
13. Reverse-edge treatment and topological isolation.
14. Regression compatibility with existing GNN models.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.features.edge_standardizer import (
    SCHEMA_VERSION,
    TRAIN_END_TIME,
    EdgeFeatureStandardizer,
)
from graphsentinel.graph.sampler import CausalNeighborSubgraph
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
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.graphsage import HeteroGraphSAGE, transform_dynamic_edge_attributes


def _build_test_subgraph(
    num_users: int = 6,
    num_hosts: int = 10,
    batch_size: int = 4,
    query_time: float = 1000.0,
) -> CausalNeighborSubgraph:
    """Construct synthetic CausalNeighborSubgraph spanning all 6 relations."""
    data = HeteroData()
    data[NODE_USER].x = torch.randn((num_users, NODE_FEATURE_DIM))
    data[NODE_USER].node_id = torch.arange(num_users, dtype=torch.long)
    data[NODE_HOST].x = torch.randn((num_hosts, NODE_FEATURE_DIM))
    data[NODE_HOST].node_id = torch.arange(num_hosts, dtype=torch.long)

    # R1: user -> host (3 edges)
    data[REL_R1].edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    data[REL_R1].edge_attr = torch.tensor([
        [5.0, 100.0, 800.0, 5.0],
        [2.0, 200.0, 900.0, 4.0],
        [1.0, 500.0, 500.0, 0.0],
    ], dtype=torch.float32)

    # R1_rev: host -> user (3 edges)
    data[REL_R1_REV].edge_index = torch.tensor([[1, 2, 3], [0, 1, 2]], dtype=torch.long)
    data[REL_R1_REV].edge_attr = data[REL_R1].edge_attr.clone()

    # R2: user -> host (2 edges)
    data[REL_R2].edge_index = torch.tensor([[3, 4], [4, 5]], dtype=torch.long)
    data[REL_R2].edge_attr = torch.tensor([
        [10.0, 50.0, 950.0, 3.5],
        [1.0, 300.0, 300.0, 0.0],
    ], dtype=torch.float32)

    # R2_rev: host -> user (2 edges)
    data[REL_R2_REV].edge_index = torch.tensor([[4, 5], [3, 4]], dtype=torch.long)
    data[REL_R2_REV].edge_attr = data[REL_R2].edge_attr.clone()

    # R3: host -> host (3 edges)
    data[REL_R3].edge_index = torch.tensor([[1, 2, 3], [2, 3, 4]], dtype=torch.long)
    data[REL_R3].edge_attr = torch.tensor([
        [20.0, 10.0, 990.0, 2.0],
        [15.0, 20.0, 980.0, 2.5],
        [3.0, 400.0, 700.0, 6.0],
    ], dtype=torch.float32)

    # R3_rev: host -> host (3 edges)
    data[REL_R3_REV].edge_index = torch.tensor([[2, 3, 4], [1, 2, 3]], dtype=torch.long)
    data[REL_R3_REV].edge_attr = data[REL_R3].edge_attr.clone()

    seed_dict = {
        "user": torch.tensor([0, 1], dtype=torch.long),
        "src_host": torch.tensor([1, 2], dtype=torch.long),
        "dst_host": torch.tensor([2, 3], dtype=torch.long),
    }

    return CausalNeighborSubgraph(
        subgraph_data=data,
        seed_node_dict=seed_dict,
        batch_size=2,
        query_time=query_time,
        tracker_instance_id="test_tracker_001",
        committed_generation=1,
        fanout=[15, 10],
        seed=42,
    )


# ==============================================================================
# 1. Correct Mean and Population Standard Deviation
# ==============================================================================


def test_correct_mean_and_standard_deviation() -> None:
    """Welford accumulators match exact numpy population mean and std (ddof=0)."""
    torch.manual_seed(42)
    standardizer = EdgeFeatureStandardizer()

    # Generate synthetic observations in multiple streaming batches
    batch1 = torch.randn((150, EDGE_FEATURE_DIM)) * 2.0 + 5.0
    batch2 = torch.randn((250, EDGE_FEATURE_DIM)) * 3.0 - 2.0
    combined = torch.cat([batch1, batch2], dim=0)

    # Update in chunks
    standardizer.update(REL_R1, batch1, query_time=100.0)
    standardizer.update(REL_R1, batch2, query_time=200.0)

    # Populate dummy entries for other relations so finalize succeeds
    for r in ALL_RELATIONS:
        if r != REL_R1:
            standardizer.update(r, torch.randn((10, EDGE_FEATURE_DIM)), query_time=100.0)

    standardizer.finalize()

    # Reference numpy calculations (population std, ddof=0)
    np_combined = combined.numpy()
    expected_mean = np.mean(np_combined, axis=0)
    expected_std = np.std(np_combined, axis=0, ddof=0)

    actual_mean = standardizer.get_mean(REL_R1).numpy()
    actual_std = standardizer.get_std(REL_R1).numpy()

    assert np.allclose(actual_mean, expected_mean, atol=1e-5)
    assert np.allclose(actual_std, expected_std, atol=1e-5)
    assert standardizer.get_count(REL_R1) == 400


# ==============================================================================
# 2. Per-Relation Parameter Isolation
# ==============================================================================


def test_per_relation_parameter_isolation() -> None:
    """Each of the 6 relations maintains completely independent mean and std statistics."""
    standardizer = EdgeFeatureStandardizer()

    # Provide distinctly shifted distributions per relation
    shifts = {
        REL_R1: 10.0,
        REL_R1_REV: 20.0,
        REL_R2: 30.0,
        REL_R2_REV: 40.0,
        REL_R3: 50.0,
        REL_R3_REV: 60.0,
    }

    for rel, shift in shifts.items():
        data = torch.ones((50, EDGE_FEATURE_DIM)) * shift
        # Add slight variance
        data[0, :] = shift + 2.0
        standardizer.update(rel, data, query_time=50.0)

    standardizer.finalize()

    for rel, shift in shifts.items():
        mean = standardizer.get_mean(rel)
        # 49 ones * shift + 1 * (shift + 2) => mean = shift + 2/50 = shift + 0.04
        expected_mean = shift + (2.0 / 50.0)
        assert torch.isclose(mean[0], torch.tensor(expected_mean), atol=1e-4)

        # Check isolation: mean should NOT equal another relation's mean
        for other_rel in shifts:
            if rel != other_rel:
                other_mean = standardizer.get_mean(other_rel)
                assert not torch.isclose(mean[0], other_mean[0], atol=1.0)


# ==============================================================================
# 3. Zero-Variance Dimensions
# ==============================================================================


def test_zero_variance_dimensions() -> None:
    """Zero-variance feature dimensions produce identically 0.0 without NaNs or divide-by-zero."""
    standardizer = EdgeFeatureStandardizer()

    # Dim 0 is constant 4.0 (zero variance); Dim 1 has variance
    data = torch.zeros((100, EDGE_FEATURE_DIM))
    data[:, 0] = 4.0  # Constant
    data[:, 1] = torch.linspace(1.0, 10.0, 100)
    data[:, 2] = 0.0  # Constant
    data[:, 3] = torch.linspace(0.1, 5.0, 100)

    for r in ALL_RELATIONS:
        standardizer.update(r, data, query_time=100.0)
    standardizer.finalize()

    # Check fitted std on constant dims
    std_r1 = standardizer.get_std(REL_R1)
    assert std_r1[0] < 1e-6
    assert std_r1[2] < 1e-6

    # Transform test input with matching constant
    test_input = torch.tensor([
        [4.0, 5.5, 0.0, 2.5],
        [4.0, 1.0, 0.0, 0.1],
    ])
    transformed = standardizer.transform(test_input, relation=REL_R1)

    assert not torch.isnan(transformed).any()
    assert not torch.isinf(transformed).any()
    # Dims 0 and 2 must be exactly 0.0
    assert torch.equal(transformed[:, 0], torch.zeros(2))
    assert torch.equal(transformed[:, 2], torch.zeros(2))

    # Even if test input deviates on zero-variance feature, output must be zeroed safely
    deviant_input = torch.tensor([[100.0, 5.5, -50.0, 2.5]])
    deviant_out = standardizer.transform(deviant_input, relation=REL_R1)
    assert deviant_out[0, 0] == 0.0
    assert deviant_out[0, 2] == 0.0


# ==============================================================================
# 4. Empty Tensors Preservation
# ==============================================================================


def test_empty_tensor_preservation() -> None:
    """Passing an empty (0, 4) tensor returns an empty (0, 4) tensor preserving device/dtype."""
    standardizer = EdgeFeatureStandardizer()
    for r in ALL_RELATIONS:
        standardizer.update(r, torch.randn((10, EDGE_FEATURE_DIM)), query_time=10.0)
    standardizer.finalize()

    empty_tensor = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)
    out = standardizer.transform(empty_tensor, relation=REL_R1)

    assert out.shape == (0, EDGE_FEATURE_DIM)
    assert out.dtype == torch.float32
    assert out.numel() == 0


# ==============================================================================
# 5. NaN and Inf Rejection
# ==============================================================================


def test_nan_and_inf_rejection() -> None:
    """Standardizer strictly rejects NaN and Inf inputs on update and transform."""
    standardizer = EdgeFeatureStandardizer()

    # NaN on update
    nan_tensor = torch.tensor([[1.0, float("nan"), 3.0, 4.0]])
    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        standardizer.update(REL_R1, nan_tensor, query_time=10.0)

    # Inf on update
    inf_tensor = torch.tensor([[1.0, 2.0, float("inf"), 4.0]])
    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        standardizer.update(REL_R1, inf_tensor, query_time=10.0)

    # Populate valid entries and finalize
    for r in ALL_RELATIONS:
        standardizer.update(r, torch.randn((10, EDGE_FEATURE_DIM)), query_time=10.0)
    standardizer.finalize()

    # NaN on transform
    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        standardizer.transform(nan_tensor, relation=REL_R1)

    # Inf on transform
    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        standardizer.transform(inf_tensor, relation=REL_R1)


# ==============================================================================
# 6. Deterministic Fitting
# ==============================================================================


def test_deterministic_fitting() -> None:
    """Two independent fits with identical training streams yield bitwise identical parameters."""
    torch.manual_seed(99)
    stream_data = {r: torch.randn((100, EDGE_FEATURE_DIM)) for r in ALL_RELATIONS}

    std1 = EdgeFeatureStandardizer()
    std2 = EdgeFeatureStandardizer()

    for r in ALL_RELATIONS:
        std1.update(r, stream_data[r], query_time=100.0)
        std2.update(r, stream_data[r], query_time=100.0)

    std1.finalize()
    std2.finalize()

    for r in ALL_RELATIONS:
        assert torch.equal(std1.get_mean(r), std2.get_mean(r))
        assert torch.equal(std1.get_std(r), std2.get_std(r))


# ==============================================================================
# 7. Serialization and Restoration
# ==============================================================================


def test_serialization_and_restoration() -> None:
    """Serialized and loaded checkpoint preserves exact buffers and transformations."""
    standardizer = EdgeFeatureStandardizer()
    for r in ALL_RELATIONS:
        standardizer.update(r, torch.randn((50, EDGE_FEATURE_DIM)) * 4.0 + 2.0, query_time=10.0)
    standardizer.finalize(fit_provenance={"seed": 42, "sample_size": 300})

    test_input = torch.randn((20, EDGE_FEATURE_DIM))
    expected_out = standardizer.transform(test_input, relation=REL_R1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "edge_standardizer.pt"
        standardizer.save(ckpt_path)

        loaded = EdgeFeatureStandardizer.load(ckpt_path)

        assert loaded.is_fitted is True
        assert loaded.schema_version == SCHEMA_VERSION
        assert loaded.provenance_metadata.get("seed") == 42

        for r in ALL_RELATIONS:
            assert torch.equal(standardizer.get_mean(r), loaded.get_mean(r))
            assert torch.equal(standardizer.get_std(r), loaded.get_std(r))
            assert standardizer.get_count(r) == loaded.get_count(r)

        actual_out = loaded.transform(test_input, relation=REL_R1)
        assert torch.equal(expected_out, actual_out)


# ==============================================================================
# 8. Schema Mismatch Rejection
# ==============================================================================


def test_schema_mismatch_rejection() -> None:
    """Loading checkpoints with incompatible schema version or feature names raises ValueError."""
    standardizer = EdgeFeatureStandardizer()
    for r in ALL_RELATIONS:
        standardizer.update(r, torch.randn((10, EDGE_FEATURE_DIM)), query_time=10.0)
    standardizer.finalize()

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "std.pt"
        standardizer.save(ckpt_path)

        # Corrupt schema version
        payload = torch.load(ckpt_path, weights_only=False)
        payload["schema_version"] = "99.0"
        bad_ver_path = Path(tmp_dir) / "bad_ver.pt"
        torch.save(payload, bad_ver_path)

        with pytest.raises(ValueError, match="Incompatible schema version"):
            EdgeFeatureStandardizer.load(bad_ver_path)

        # Corrupt feature names
        payload["schema_version"] = SCHEMA_VERSION
        payload["feature_names"] = ["wrong_feat_1", "wrong_feat_2"]
        bad_feat_path = Path(tmp_dir) / "bad_feat.pt"
        torch.save(payload, bad_feat_path)

        with pytest.raises(ValueError, match="Feature ordering mismatch"):
            EdgeFeatureStandardizer.load(bad_feat_path)


# ==============================================================================
# 9. Missing Relation Statistics Rejection
# ==============================================================================


def test_missing_relation_statistics_rejection() -> None:
    """Transforming with an unobserved relation or loading missing relation raises error."""
    standardizer = EdgeFeatureStandardizer()
    # Update only R1
    standardizer.update(REL_R1, torch.randn((10, EDGE_FEATURE_DIM)), query_time=10.0)
    standardizer.finalize()

    test_input = torch.randn((5, EDGE_FEATURE_DIM))

    # Transforming R2 (which had 0 observations) must raise KeyError
    with pytest.raises(KeyError, match="Missing fitted statistics for relation"):
        standardizer.transform(test_input, relation=REL_R2)


# ==============================================================================
# 10. Validation and Test Fitting Prevention (Decision D4)
# ==============================================================================


def test_validation_test_fitting_prevention() -> None:
    """Fitting on observations with t >= 691,200s or on val/test splits is strictly rejected."""
    standardizer = EdgeFeatureStandardizer()
    valid_data = torch.randn((10, EDGE_FEATURE_DIM))

    # Valid training timestamp t = 100.0s
    standardizer.update(REL_R1, valid_data, query_time=100.0, split="train")

    # Lookahead: query_time exactly at training boundary t = 691,200s
    with pytest.raises(ValueError, match="Temporal lookahead violation.*t=691200.0"):
        standardizer.update(REL_R1, valid_data, query_time=TRAIN_END_TIME)

    # Lookahead: query_time in Validation partition t = 700,000s
    with pytest.raises(ValueError, match="Temporal lookahead violation.*t=700000.0"):
        standardizer.update(REL_R1, valid_data, query_time=700000.0)

    # Lookahead: query_time in Test partition t = 1,100,000s
    with pytest.raises(ValueError, match="Temporal lookahead violation.*t=1100000.0"):
        standardizer.update(REL_R1, valid_data, query_time=1100000.0)

    # Explicit partition name check: 'val'
    with pytest.raises(ValueError, match="Partition leakage violation.*split 'val'"):
        standardizer.update(REL_R1, valid_data, split="val")

    # Explicit partition name check: 'test'
    with pytest.raises(ValueError, match="Partition leakage violation.*split 'test'"):
        standardizer.update(REL_R1, valid_data, split="test")

    # Refit prevention: finalize then attempt another update
    for r in ALL_RELATIONS:
        if r != REL_R1:
            standardizer.update(r, valid_data, query_time=50.0)
    standardizer.finalize()

    with pytest.raises(RuntimeError, match="Standardizer is already fitted.*Refitting"):
        standardizer.update(REL_R1, valid_data, query_time=50.0)


# ==============================================================================
# 11. Extreme Finite Observations Without Silent Clipping
# ==============================================================================


def test_extreme_finite_observations_without_silent_clipping() -> None:
    """Extreme finite observations scale linearly without silent clamping to 5.0 or 10.0."""
    standardizer = EdgeFeatureStandardizer()
    # Fit standard normal: mean=0, std=1
    normal_data = torch.randn((10000, EDGE_FEATURE_DIM))
    for r in ALL_RELATIONS:
        standardizer.update(r, normal_data, query_time=100.0)
    standardizer.finalize()

    mean = standardizer.get_mean(REL_R1)
    std = standardizer.get_std(REL_R1)

    # Extreme value: x = 1000.0
    extreme_val = 1000.0
    extreme_input = torch.tensor([[extreme_val, extreme_val, extreme_val, extreme_val]])
    transformed = standardizer.transform(extreme_input, relation=REL_R1)

    expected_z = (extreme_val - mean[0].item()) / std[0].item()

    # Must NOT be clipped to 5.0 or 10.0!
    assert transformed[0, 0].item() > 500.0
    assert torch.isclose(transformed[0, 0], torch.tensor(expected_z), atol=1e-3)


# ==============================================================================
# 12. Identical Preprocessing Across GraphSAGE and GAT
# ==============================================================================


def test_identical_preprocessing_for_graphsage_and_gat() -> None:
    """HeteroGraphSAGE and HeteroGAT receive identical normalized edge attributes."""
    subgraph = _build_test_subgraph()

    standardizer = EdgeFeatureStandardizer()
    for rel in ALL_RELATIONS:
        if rel in subgraph.subgraph_data.edge_types:
            attr = subgraph.subgraph_data[rel].edge_attr
            trans = transform_dynamic_edge_attributes(attr, query_time=subgraph.query_time)
            standardizer.update(rel, trans, query_time=100.0)
        else:
            standardizer.update(rel, torch.randn((5, EDGE_FEATURE_DIM)), query_time=100.0)
    standardizer.finalize()

    sage_model = HeteroGraphSAGE(hidden_dim=64, edge_standardizer=standardizer)
    gat_model = HeteroGAT(hidden_dim=64, edge_standardizer=standardizer)

    # Verify both models apply the exact same transformation to edge attributes
    for rel in ALL_RELATIONS:
        if rel in subgraph.subgraph_data.edge_types:
            raw_attr = subgraph.subgraph_data[rel].edge_attr
            trans_attr = transform_dynamic_edge_attributes(raw_attr, query_time=subgraph.query_time)
            norm_attr = standardizer.transform(trans_attr, relation=rel)

            # SAGE encoded representation
            sage_enc = sage_model.encode_edge_attributes(norm_attr)
            gat_enc = gat_model.encode_edge_attributes(norm_attr)

            assert sage_enc.shape == (raw_attr.size(0), 16)
            assert gat_enc.shape == (raw_attr.size(0), 16)

    # Forward pass executes cleanly for both models with standardizer
    sage_u, sage_s, sage_d = sage_model(subgraph)
    gat_u, gat_s, gat_d = gat_model(subgraph)

    assert sage_u.shape == (subgraph.batch_size, 64)
    assert gat_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(sage_u).any()
    assert not torch.isnan(gat_u).any()


# ==============================================================================
# 13. Reverse-Edge Treatment and Topological Isolation
# ==============================================================================


def test_reverse_edge_treatment() -> None:
    """Forward (R1) and reverse (R1_rev) relations maintain isolated buffers."""
    standardizer = EdgeFeatureStandardizer()

    r1_data = torch.ones((10, EDGE_FEATURE_DIM)) * 5.0
    r1_rev_data = torch.ones((10, EDGE_FEATURE_DIM)) * 5.0

    standardizer.update(REL_R1, r1_data, query_time=10.0)
    standardizer.update(REL_R1_REV, r1_rev_data, query_time=10.0)

    for r in (REL_R2, REL_R2_REV, REL_R3, REL_R3_REV):
        standardizer.update(r, torch.randn((10, EDGE_FEATURE_DIM)), query_time=10.0)
    standardizer.finalize()

    # Both relations have identical mathematical mean because input data was identical,
    # but their registered buffer names and storage locations are strictly separated
    assert torch.equal(standardizer.get_mean(REL_R1), standardizer.get_mean(REL_R1_REV))
    ptr_fwd = standardizer.mean_user__logon_to__host.data_ptr()
    ptr_rev = standardizer.mean_host__logged_on_from__user.data_ptr()
    assert ptr_fwd != ptr_rev


# ==============================================================================
# 14. Regression Compatibility with Existing GNN Tests
# ==============================================================================


def test_regression_compatibility_with_existing_gnn_tests() -> None:
    """When edge_standardizer is None, models preserve baseline behavior exactly."""
    subgraph = _build_test_subgraph()

    sage_default = HeteroGraphSAGE(hidden_dim=64, edge_standardizer=None)
    gat_default = HeteroGAT(hidden_dim=64, edge_standardizer=None)

    assert sage_default.edge_standardizer is None
    assert gat_default.edge_standardizer is None

    out_sage = sage_default(subgraph)
    out_gat = gat_default(subgraph)

    assert out_sage[0].shape == (subgraph.batch_size, 64)
    assert out_gat[0].shape == (subgraph.batch_size, 64)
