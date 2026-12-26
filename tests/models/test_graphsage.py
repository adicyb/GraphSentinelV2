"""Unit, invariant, and performance tests for relation-aware GraphSAGE.

Verifies Step 3.3.2 requirements:
1. GraphSAGE forward-pass output dimensions.
2. USER and HOST output separation.
3. Correct operation across all six relations.
4. Relation-specific parameters are distinct.
5. Edge attributes affect message passing.
6. Edge encoder gradients are nonzero.
7. Node projection gradients are nonzero.
8. Correct mean aggregation (mathematical hand-calculated test).
9. Correct relation-level sum aggregation.
10. Zero-degree node behavior.
11. Empty relation handling.
12. Fully empty graph behavior.
13. Cold-start node behavior.
14. Residual pathway behavior.
15. No self-loops inserted.
16. Bipartite dimension correctness.
17. Seed embedding extraction correctness.
18. Compatibility with TripartiteEventScoringHead under Decision A10.
19. End-to-end HeteroGNNEventScorer forward pass.
20. Backward pass with finite gradients.
21. Deterministic output under fixed seed and evaluation mode.
22. State-dict serialization roundtrip.
23. Input graph remains unchanged after forward pass.
24. Invalid feature dimensions and non-finite input rejection.
25. Bounded performance validation (runtime and memory profiling).
"""

from __future__ import annotations

import io
import time

import pytest
import torch
from torch_geometric.data import HeteroData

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
from graphsentinel.models.gnn_base import (
    HeteroGNNEventScorer,
    TripartiteEventScoringHead,
)
from graphsentinel.models.graphsage import (
    EdgeConditionedSAGEConv,
    HeteroGraphSAGE,
    transform_dynamic_edge_attributes,
)
from graphsentinel.models.loss import MarginRankingLoss


def _build_test_subgraph(
    num_users: int = 6,
    num_hosts: int = 10,
    batch_size: int = 4,
    populate_all_relations: bool = True,
    query_time: float = 1000.0,
) -> CausalNeighborSubgraph:
    """Construct a synthetic CausalNeighborSubgraph spanning all 6 relations."""
    data = HeteroData()
    data[NODE_USER].x = torch.randn((num_users, NODE_FEATURE_DIM))
    data[NODE_USER].node_id = torch.arange(num_users, dtype=torch.long)
    data[NODE_HOST].x = torch.randn((num_hosts, NODE_FEATURE_DIM))
    data[NODE_HOST].node_id = torch.arange(num_hosts, dtype=torch.long)

    # Populate 6 directed relations
    if populate_all_relations:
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

        # R3: host -> host (4 edges)
        data[REL_R3].edge_index = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)
        data[REL_R3].edge_attr = torch.tensor([
            [20.0, 10.0, 990.0, 2.0],
            [15.0, 20.0, 980.0, 2.5],
            [3.0, 400.0, 700.0, 6.0],
            [1.0, 800.0, 800.0, 0.0],
        ], dtype=torch.float32)

        # R3_rev: host -> host (4 edges)
        data[REL_R3_REV].edge_index = torch.tensor([[2, 3, 4, 5], [1, 2, 3, 4]], dtype=torch.long)
        data[REL_R3_REV].edge_attr = data[REL_R3].edge_attr.clone()
    else:
        for rel in ALL_RELATIONS:
            data[rel].edge_index = torch.empty((2, 0), dtype=torch.long)
            data[rel].edge_attr = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    seed_node_dict = {
        "user": torch.arange(batch_size, dtype=torch.long) % num_users,
        "src_host": (torch.arange(batch_size, dtype=torch.long) + 1) % num_hosts,
        "dst_host": (torch.arange(batch_size, dtype=torch.long) + 2) % num_hosts,
    }

    return CausalNeighborSubgraph(
        subgraph_data=data,
        seed_node_dict=seed_node_dict,
        batch_size=batch_size,
        query_time=query_time,
        tracker_instance_id="test_tracker",
        committed_generation=5,
        fanout=[15, 10],
        seed=42,
    )


# ==============================================================================
# Mathematical Unit Tests for EdgeConditionedSAGEConv
# ==============================================================================


def test_correct_mean_aggregation_hand_calculated() -> None:
    """Verify that aggregation is genuinely a MEAN over incoming messages, not a sum.

    Setup:
        Destination node D0 has two incoming edges:
            S0 -> D0 with h_S0 = [1.0], e_0 = [0.5]
            S1 -> D0 with h_S1 = [2.0], e_1 = [1.5]
        Destination node D1 has zero incoming edges.
        Weights: W_neigh = 1.0, W_edge = 1.0, root_weight = False.
        Messages:
            m_0 = 1.0 * 1.0 + 1.0 * 0.5 = 1.5
            m_1 = 1.0 * 2.0 + 1.0 * 1.5 = 3.5
        Expected D0 = (1.5 + 3.5) / 2 = 2.5 (Mean) [Sum would be 5.0]
        Expected D1 = 0.0 (Zero incoming edges)
    """
    conv = EdgeConditionedSAGEConv(
        in_channels=(1, 1),
        out_channels=1,
        edge_dim=1,
        root_weight=False,
    )
    conv.lin_neigh.weight.data.fill_(1.0)
    conv.lin_edge.weight.data.fill_(1.0)

    x_src = torch.tensor([[1.0], [2.0]])
    x_dst = torch.tensor([[0.0], [0.0]])
    edge_index = torch.tensor([[0, 1], [0, 0]], dtype=torch.long)
    edge_attr = torch.tensor([[0.5], [1.5]])

    out = conv((x_src, x_dst), edge_index, edge_attr)

    assert torch.isclose(out[0], torch.tensor([2.5])), f"Expected 2.5 (mean), got {out[0].item()}"
    assert torch.isclose(out[1], torch.tensor([0.0])), f"Expected 0.0, got {out[1].item()}"


def test_zero_degree_node_behavior_and_root_transformation() -> None:
    """Zero-degree nodes with root_weight=True must receive exact W_root * x_dst representation."""
    conv = EdgeConditionedSAGEConv(
        in_channels=(1, 1),
        out_channels=1,
        edge_dim=1,
        root_weight=True,
        bias=False,
    )
    conv.lin_neigh.weight.data.fill_(1.0)
    conv.lin_edge.weight.data.fill_(1.0)
    conv.lin_root.weight.data.fill_(3.0)

    x_src = torch.tensor([[1.0]])
    x_dst = torch.tensor([[2.0], [4.0]])  # D0 has incoming edge, D1 has zero incoming edges
    edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    edge_attr = torch.tensor([[1.0]])

    out = conv((x_src, x_dst), edge_index, edge_attr)

    # D0: W_root * 2.0 + (1.0 * 1.0 + 1.0 * 1.0) = 6.0 + 2.0 = 8.0
    assert torch.isclose(out[0], torch.tensor([8.0]))
    # D1: W_root * 4.0 + 0.0 = 12.0
    assert torch.isclose(out[1], torch.tensor([12.0]))
    assert not torch.isnan(out).any()


def test_bipartite_dimension_correctness() -> None:
    """EdgeConditionedSAGEConv must support different in_channels for source and destination."""
    d_src = 16
    d_dst = 32
    d_out = 64
    d_edge = 8

    conv = EdgeConditionedSAGEConv(
        in_channels=(d_src, d_dst),
        out_channels=d_out,
        edge_dim=d_edge,
    )

    x_src = torch.randn((5, d_src))
    x_dst = torch.randn((9, d_dst))
    edge_index = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    edge_attr = torch.randn((3, d_edge))

    out = conv((x_src, x_dst), edge_index, edge_attr)
    assert out.shape == (9, d_out)


def test_no_self_loops_inserted() -> None:
    """EdgeConditionedSAGEConv must never augment edge_index with self-loops."""
    conv = EdgeConditionedSAGEConv(
        in_channels=(8, 8),
        out_channels=16,
        edge_dim=4,
    )
    x = torch.randn((4, 8))
    orig_edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    edge_attr = torch.randn((2, 4))

    # Record edge_index before and assert it is not mutated
    copied_index = orig_edge_index.clone()
    _ = conv(x, orig_edge_index, edge_attr)
    assert torch.equal(orig_edge_index, copied_index)


# ==============================================================================
# HeteroGraphSAGE Full Architecture Tests
# ==============================================================================


def test_graphsage_forward_output_dimensions() -> None:
    """HeteroGraphSAGE forward pass must output (B, 64) for (h_user, h_src_host, h_dst_host)."""
    subgraph = _build_test_subgraph(batch_size=4)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (4, 64)
    assert h_s.shape == (4, 64)
    assert h_d.shape == (4, 64)
    assert not torch.isnan(h_u).any()
    assert not torch.isnan(h_s).any()
    assert not torch.isnan(h_d).any()


def test_user_and_host_output_separation() -> None:
    """encode_nodes outputs separate tensors for USER and HOST entities."""
    subgraph = _build_test_subgraph(num_users=7, num_hosts=12, batch_size=4)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)

    node_emb = model.encode_nodes(subgraph)

    assert set(node_emb.keys()) == {NODE_USER, NODE_HOST}
    assert node_emb[NODE_USER].shape == (7, 64)
    assert node_emb[NODE_HOST].shape == (12, 64)


def test_correct_operation_across_all_six_relations() -> None:
    """Verify that all six forward and reverse relations participate in message passing."""
    subgraph = _build_test_subgraph(populate_all_relations=True)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)

    # Check that layer 0 contains all 6 relation operators
    layer0_convs = model.layers[0].hetero_conv.convs
    for rel in ALL_RELATIONS:
        assert rel in layer0_convs

    h_u, h_s, h_d = model(subgraph)
    assert h_u.shape[0] == subgraph.batch_size


def test_relation_specific_parameters_are_distinct() -> None:
    """Parameters of the six relation operators must be distinct."""
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)
    layer0_convs = model.layers[0].hetero_conv.convs

    weights: list[torch.Tensor] = [
        layer0_convs[rel].lin_neigh.weight for rel in ALL_RELATIONS
    ]

    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            assert not torch.equal(weights[i], weights[j]), (
                f"Weights for relations {ALL_RELATIONS[i]} and {ALL_RELATIONS[j]} are identical"
            )


def test_edge_attributes_affect_message_passing() -> None:
    """Modifying dynamic edge attributes must change the output representations."""
    subgraph_a = _build_test_subgraph(populate_all_relations=True)
    subgraph_b = _build_test_subgraph(populate_all_relations=True)

    # Perturb edge attributes in subgraph_b
    subgraph_b.subgraph_data[REL_R1].edge_attr = (
        subgraph_a.subgraph_data[REL_R1].edge_attr + 50.0
    )

    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        h_u_a, h_s_a, h_d_a = model(subgraph_a)
        h_u_b, h_s_b, h_d_b = model(subgraph_b)

    # Outputs must differ due to edge attribute influence
    assert not torch.equal(h_s_a, h_s_b)


def test_edge_encoder_gradients_are_nonzero() -> None:
    """Gradients must flow into the edge encoder during backprop."""
    subgraph = _build_test_subgraph()
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)
    loss = (h_u.sum() + h_s.sum() + h_d.sum())
    loss.backward()

    # Edge encoder linear weight has non-zero gradient
    edge_lin_weight = model.edge_encoder[0].weight
    assert edge_lin_weight.grad is not None
    assert (edge_lin_weight.grad != 0.0).any()
    assert not torch.isnan(edge_lin_weight.grad).any()


def test_node_projection_gradients_are_nonzero() -> None:
    """Gradients must flow into user_proj and host_proj during backprop."""
    subgraph = _build_test_subgraph()
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)
    loss = (h_u.sum() + h_s.sum() + h_d.sum())
    loss.backward()

    assert model.user_proj[0].weight.grad is not None
    assert (model.user_proj[0].weight.grad != 0.0).any()

    assert model.host_proj[0].weight.grad is not None
    assert (model.host_proj[0].weight.grad != 0.0).any()


def test_empty_relation_handling() -> None:
    """Subgraph where some relations have zero edges executes cleanly without NaNs."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    # Give edges only to R1; leave all other 5 relations empty
    subgraph.subgraph_data[REL_R1].edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    subgraph.subgraph_data[REL_R1].edge_attr = torch.randn((2, EDGE_FEATURE_DIM))

    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)
    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(h_u).any()


def test_fully_empty_graph_behavior() -> None:
    """Subgraph where all relations are empty executes with valid representations."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)

    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(h_u).any()
    assert not torch.isnan(h_s).any()
    assert not torch.isnan(h_d).any()


def test_cold_start_node_behavior() -> None:
    """Cold-start nodes with all-zero structural features produce valid normalized embeddings."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    # Zero all features
    subgraph.subgraph_data[NODE_USER].x.fill_(0.0)
    subgraph.subgraph_data[NODE_HOST].x.fill_(0.0)

    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    h_u, h_s, h_d = model(subgraph)
    assert not torch.isnan(h_u).any()
    assert not (h_u == 0.0).all()


def test_residual_pathway_behavior() -> None:
    """Residual self-projection ensures nodes retain representation without neighbors."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        h_u, _, _ = model(subgraph)

    assert h_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(h_u).any()


def test_seed_embedding_extraction_correctness() -> None:
    """Event representations match exact gathered rows from full node embedding matrices."""
    subgraph = _build_test_subgraph(batch_size=3)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        node_emb = model.encode_nodes(subgraph)
        h_u, h_s, h_d = model(subgraph)

    user_seeds = subgraph.seed_node_dict["user"]
    src_seeds = subgraph.seed_node_dict["src_host"]
    dst_seeds = subgraph.seed_node_dict["dst_host"]

    assert torch.equal(h_u, node_emb[NODE_USER][user_seeds])
    assert torch.equal(h_s, node_emb[NODE_HOST][src_seeds])
    assert torch.equal(h_d, node_emb[NODE_HOST][dst_seeds])


def test_compatibility_with_tripartite_scoring_head() -> None:
    """HeteroGraphSAGE output passes into TripartiteEventScoringHead under Decision A10."""
    subgraph = _build_test_subgraph(batch_size=4)
    encoder = HeteroGraphSAGE(hidden_dim=64, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=64)

    h_u, h_s, h_d = encoder(subgraph)
    score = head(h_u, h_s, h_d)

    assert score.shape == (4, 1)
    assert not torch.isnan(score).any()


def test_end_to_end_hetero_gnn_event_scorer() -> None:
    """HeteroGNNEventScorer composes HeteroGraphSAGE with TripartiteEventScoringHead."""
    subgraph = _build_test_subgraph(batch_size=5)
    encoder = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    scorer = HeteroGNNEventScorer(encoder=encoder)
    scorer.eval()

    score = scorer(subgraph)
    anomaly_score = scorer.predict_anomaly_scores(subgraph)

    assert score.shape == (5, 1)
    assert torch.allclose(anomaly_score, -score)


def test_backward_pass_with_finite_gradients() -> None:
    """End-to-end forward and backward pass with MarginRankingLoss produces finite gradients."""
    subgraph_pos = _build_test_subgraph(batch_size=4)
    subgraph_neg = _build_test_subgraph(batch_size=4)

    encoder = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    scorer = HeteroGNNEventScorer(encoder=encoder)
    loss_fn = MarginRankingLoss(margin=1.0)

    s_pos = scorer(subgraph_pos)
    s_neg = scorer(subgraph_neg)

    loss = loss_fn(s_pos, s_neg)
    loss.backward()

    for name, param in scorer.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has None grad"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN grad"


def test_deterministic_output_fixed_seed_eval() -> None:
    """Model in eval mode produces bitwise identical representations for the same input."""
    subgraph = _build_test_subgraph(batch_size=4)

    torch.manual_seed(999)
    model1 = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.1)
    model1.eval()

    torch.manual_seed(999)
    model2 = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.1)
    model2.eval()

    with torch.no_grad():
        out1 = model1(subgraph)
        out2 = model2(subgraph)

    assert torch.equal(out1[0], out2[0])
    assert torch.equal(out1[1], out2[1])
    assert torch.equal(out1[2], out2[2])


def test_state_dict_serialization_roundtrip() -> None:
    """Model serialization via state_dict roundtrip preserves bitwise output equivalence."""
    subgraph = _build_test_subgraph(batch_size=4)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        orig_out = model(subgraph)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    fresh_model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)
    fresh_model.load_state_dict(torch.load(buffer, weights_only=True))
    fresh_model.eval()

    with torch.no_grad():
        reloaded_out = fresh_model(subgraph)

    assert torch.equal(orig_out[0], reloaded_out[0])
    assert torch.equal(orig_out[1], reloaded_out[1])
    assert torch.equal(orig_out[2], reloaded_out[2])


def test_input_graph_remains_unchanged() -> None:
    """Forward pass must not mutate input subgraph tensors in-place."""
    subgraph = _build_test_subgraph(batch_size=4)

    # Snapshot tensor copies
    user_x_orig = subgraph.subgraph_data[NODE_USER].x.clone()
    host_x_orig = subgraph.subgraph_data[NODE_HOST].x.clone()
    r1_idx_orig = subgraph.subgraph_data[REL_R1].edge_index.clone()
    r1_attr_orig = subgraph.subgraph_data[REL_R1].edge_attr.clone()

    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2)
    _ = model(subgraph)

    assert torch.equal(subgraph.subgraph_data[NODE_USER].x, user_x_orig)
    assert torch.equal(subgraph.subgraph_data[NODE_HOST].x, host_x_orig)
    assert torch.equal(subgraph.subgraph_data[REL_R1].edge_index, r1_idx_orig)
    assert torch.equal(subgraph.subgraph_data[REL_R1].edge_attr, r1_attr_orig)


def test_transform_dynamic_edge_attributes() -> None:
    """Dynamic edge attribute transform converts timestamps into relative recency and lifespan."""
    raw_attr = torch.tensor([
        [5.0, 1000.0, 5000.0, 3.0],
        [0.0, -1.0, -1.0, 0.0],
    ], dtype=torch.float32)
    query_time = 91400.0

    transformed = transform_dynamic_edge_attributes(raw_attr, query_time=query_time)

    # 0: log1p(5.0)
    assert torch.isclose(transformed[0, 0], torch.log1p(torch.tensor(5.0)))
    # 1: (91400.0 - 5000.0) / 86400.0 = 86400.0 / 86400.0 = 1.0 day
    assert torch.isclose(transformed[0, 1], torch.tensor(1.0))
    # 2: (5000.0 - 1000.0) / 86400.0
    assert torch.isclose(transformed[0, 2], torch.tensor(4000.0 / 86400.0))
    # 3: log_interval
    assert torch.isclose(transformed[0, 3], torch.tensor(3.0))

    # Unobserved/cold-start edge: recency=0.0, lifespan=0.0
    assert torch.isclose(transformed[1, 1], torch.tensor(0.0))
    assert torch.isclose(transformed[1, 2], torch.tensor(0.0))


def test_invalid_feature_dimensions_and_non_finite_rejection() -> None:
    """Model rejects invalid dimensions and non-finite features."""
    model = HeteroGraphSAGE(hidden_dim=64)

    # 1. Invalid node feature dimension
    subgraph_bad_dim = _build_test_subgraph()
    subgraph_bad_dim.subgraph_data[NODE_USER].x = torch.randn((5, 10))  # Expected 4
    with pytest.raises(ValueError, match="Expected user feature dim 4"):
        model(subgraph_bad_dim)

    # 2. NaN in node features
    subgraph_nan = _build_test_subgraph()
    subgraph_nan.subgraph_data[NODE_USER].x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        model(subgraph_nan)

    # 3. Inf in edge attributes
    subgraph_inf = _build_test_subgraph()
    subgraph_inf.subgraph_data[REL_R1].edge_attr[0, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        model(subgraph_inf)


# ==============================================================================
# Bounded Performance Benchmark (Section 9)
# ==============================================================================


def test_bounded_performance_runtime_and_memory() -> None:
    """Benchmark forward and backward runtime and memory on CPU and GPU (if available).

    Target: Peak VRAM < 1.2 GB (safety ceiling 3.5 GB).
    """
    subgraph = _build_test_subgraph(num_users=200, num_hosts=500, batch_size=64)
    model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0)

    # 1. CPU profiling
    t0 = time.perf_counter()
    h_u, h_s, h_d = model(subgraph)
    forward_cpu_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    loss = (h_u.sum() + h_s.sum() + h_d.sum())
    loss.backward()
    backward_cpu_ms = (time.perf_counter() - t0) * 1000.0

    assert forward_cpu_ms < 500.0, f"CPU forward pass too slow: {forward_cpu_ms:.2f} ms"
    assert backward_cpu_ms < 1000.0, f"CPU backward pass too slow: {backward_cpu_ms:.2f} ms"

    # 2. GPU profiling (if CUDA available on RTX 3050)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)

        gpu_model = HeteroGraphSAGE(hidden_dim=64, num_layers=2, dropout=0.0).to(device)

        # Move subgraph tensors to GPU
        gpu_data = HeteroData()
        for ntype in subgraph.subgraph_data.node_types:
            gpu_data[ntype].x = subgraph.subgraph_data[ntype].x.to(device)
            gpu_data[ntype].node_id = subgraph.subgraph_data[ntype].node_id.to(device)
        for rel in subgraph.subgraph_data.edge_types:
            gpu_data[rel].edge_index = subgraph.subgraph_data[rel].edge_index.to(device)
            gpu_data[rel].edge_attr = subgraph.subgraph_data[rel].edge_attr.to(device)

        gpu_seeds = {k: v.to(device) for k, v in subgraph.seed_node_dict.items()}

        gpu_subgraph = CausalNeighborSubgraph(
            subgraph_data=gpu_data,
            seed_node_dict=gpu_seeds,
            batch_size=subgraph.batch_size,
            query_time=subgraph.query_time,
            tracker_instance_id=subgraph.tracker_instance_id,
            committed_generation=subgraph.committed_generation,
            fanout=subgraph.fanout,
            seed=subgraph.seed,
        )

        # Warmup pass to eliminate CUDA kernel compilation overhead
        _ = gpu_model(gpu_subgraph)
        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        gpu_u, gpu_s, gpu_d = gpu_model(gpu_subgraph)
        torch.cuda.synchronize(device)
        forward_gpu_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        gpu_loss = (gpu_u.sum() + gpu_s.sum() + gpu_d.sum())
        gpu_loss.backward()
        torch.cuda.synchronize(device)
        backward_gpu_ms = (time.perf_counter() - t0) * 1000.0

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        # Target verification: peak VRAM well under 1200 MB (1.2 GB target)
        assert peak_vram_mb < 500.0, f"Peak VRAM exceeded threshold: {peak_vram_mb:.2f} MB"
        assert forward_gpu_ms < 200.0, f"GPU forward too slow: {forward_gpu_ms:.2f} ms"
        assert backward_gpu_ms < 300.0, f"GPU backward too slow: {backward_gpu_ms:.2f} ms"
