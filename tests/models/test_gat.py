"""Unit, invariant, and performance tests for relation-aware HeteroGAT.

Verifies Step 3.3.3 requirements:
1. Forward output dimensions.
2. USER and HOST output separation.
3. Six independent relation-specific operators.
4. Attention coefficients are normalized over incoming neighbors.
5. Attention coefficients are finite.
6. Edge attributes influence attention coefficients.
7. Edge attributes influence message outputs.
8. Edge projection receives gradients.
9. Node projections receive gradients.
10. Relation-specific attention parameters receive gradients.
11. Correct multi-head concatenation in layer 1.
12. Correct multi-head averaging and projection in layer 2.
13. Root transformation applied once per node type.
14. Zero-degree node behavior.
15. Empty relation handling.
16. Fully empty graph behavior.
17. Cold-start entity behavior.
18. No self-loops inserted.
19. Bipartite dimensions support.
20. Seed embedding extraction correctness.
21. Compatibility with TripartiteEventScoringHead under Decision A10.
22. End-to-end HeteroGNNEventScorer forward pass.
23. Finite backward gradients with MarginRankingLoss.
24. Deterministic output under fixed seed and evaluation mode.
25. State-dict serialization roundtrip.
26. Input graph remains unchanged after forward pass.
27. Non-finite input rejection.
28. Invalid feature dimension rejection.
29. Hand-calculated attention normalization.
30. Hand-calculated edge-conditioned attention modulation.
31. Bounded performance validation (runtime and memory profiling on RTX 3050 / CPU).
"""

from __future__ import annotations

import io
import math
import time

import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv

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
from graphsentinel.models.gat import HeteroGAT, HeteroGATLayer
from graphsentinel.models.gnn_base import (
    HeteroGNNEventScorer,
    TripartiteEventScoringHead,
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
        # R1: user -> host (3 edges, destination node 1 has incoming edges from 0 and 1)
        data[REL_R1].edge_index = torch.tensor([[0, 1, 2], [1, 1, 2]], dtype=torch.long)
        data[REL_R1].edge_attr = torch.tensor([
            [5.0, 100.0, 800.0, 5.0],
            [2.0, 200.0, 900.0, 4.0],
            [1.0, 500.0, 500.0, 0.0],
        ], dtype=torch.float32)

        # R1_rev: host -> user (2 edges, destination node 0 has incoming edges from 1 and 2)
        data[REL_R1_REV].edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.long)
        data[REL_R1_REV].edge_attr = data[REL_R1].edge_attr[:2].clone()

        # R2: user -> host (2 edges, destination node 4 has incoming edges from 3 and 4)
        data[REL_R2].edge_index = torch.tensor([[3, 4], [4, 4]], dtype=torch.long)
        data[REL_R2].edge_attr = torch.tensor([
            [10.0, 50.0, 950.0, 3.5],
            [1.0, 300.0, 300.0, 0.0],
        ], dtype=torch.float32)

        # R2_rev: host -> user (2 edges, destination node 3 has incoming edges from 4 and 5)
        data[REL_R2_REV].edge_index = torch.tensor([[4, 5], [3, 3]], dtype=torch.long)
        data[REL_R2_REV].edge_attr = data[REL_R2].edge_attr.clone()

        # R3: host -> host (3 edges, destination node 2 has incoming edges from 1 and 3)
        data[REL_R3].edge_index = torch.tensor([[1, 3, 4], [2, 2, 5]], dtype=torch.long)
        data[REL_R3].edge_attr = torch.tensor([
            [20.0, 10.0, 990.0, 2.0],
            [15.0, 20.0, 980.0, 2.5],
            [3.0, 400.0, 700.0, 6.0],
        ], dtype=torch.float32)

        # R3_rev: host -> host (2 edges, destination node 1 has incoming edges from 2 and 3)
        data[REL_R3_REV].edge_index = torch.tensor([[2, 3], [1, 1]], dtype=torch.long)
        data[REL_R3_REV].edge_attr = data[REL_R3].edge_attr[:2].clone()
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
        tracker_instance_id="test_tracker_gat",
        committed_generation=5,
        fanout=[15, 10],
        seed=42,
    )


# ==============================================================================
# Hand-Calculated Mathematical Unit Tests for Edge-Conditioned GATv2
# ==============================================================================


def test_hand_calculated_attention_normalization() -> None:
    """Hand-calculated mathematical verification of attention softmax normalization.

    Setup:
        Destination node D0 receives 2 incoming edges from S0 and S1.
        x_src = [[1.0], [2.0]], x_dst = [[0.0]]
        e0 = [1.0], e1 = [2.0]
        All weights (W_src, W_tgt, W_edge, a) = 1.0, bias = False, negative_slope = 0.2.
        For edge 0: z0 = 0.0 + 1.0 + 1.0 = 2.0 -> LeakyReLU(2.0) = 2.0 -> a^T z0 = 2.0
        For edge 1: z1 = 0.0 + 2.0 + 2.0 = 4.0 -> LeakyReLU(4.0) = 4.0 -> a^T z1 = 4.0
        Softmax:
            Delta = 4.0 - 2.0 = 2.0
            alpha_0 = 1 / (1 + exp(2.0)) approx 0.1192029
            alpha_1 = exp(2.0) / (1 + exp(2.0)) approx 0.8807971
        Output at D0:
            out = alpha_0 * (1.0) + alpha_1 * (2.0) approx 1.8807971
    """
    conv = GATv2Conv(
        in_channels=(1, 1),
        out_channels=1,
        heads=1,
        concat=False,
        edge_dim=1,
        add_self_loops=False,
        bias=False,
    )
    conv.eval()

    conv.lin_l.weight.data.fill_(1.0)
    conv.lin_r.weight.data.fill_(1.0)
    conv.lin_edge.weight.data.fill_(1.0)
    conv.att.data.fill_(1.0)

    x_src = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
    x_dst = torch.tensor([[0.0]], dtype=torch.float32)
    edge_index = torch.tensor([[0, 1], [0, 0]], dtype=torch.long)
    edge_attr = torch.tensor([[1.0], [2.0]], dtype=torch.float32)

    with torch.no_grad():
        out, (_, alpha) = conv(
            (x_src, x_dst), edge_index, edge_attr, return_attention_weights=True
        )

    e2 = math.exp(2.0)
    expected_alpha_0 = 1.0 / (1.0 + e2)
    expected_alpha_1 = e2 / (1.0 + e2)
    expected_out = expected_alpha_0 * 1.0 + expected_alpha_1 * 2.0

    assert torch.isclose(alpha[0, 0], torch.tensor(expected_alpha_0), atol=1e-5)
    assert torch.isclose(alpha[1, 0], torch.tensor(expected_alpha_1), atol=1e-5)
    assert torch.isclose(alpha.sum(dim=0)[0], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(out[0, 0], torch.tensor(expected_out), atol=1e-5)


def test_hand_calculated_edge_conditioned_attention() -> None:
    """Identical source nodes receive different attention weights purely from edge attributes.

    Setup:
        S0 and S1 have identical features x_src = [[1.0], [1.0]].
        Edge attributes differ: e0 = [1.0], e1 = [2.0].
        Weights = 1.0.
        z0 = 0.0 + 1.0 + 1.0 = 2.0
        z1 = 0.0 + 1.0 + 2.0 = 3.0
        Delta = 1.0
        alpha_0 = 1 / (1 + exp(1.0)) approx 0.2689414
        alpha_1 = exp(1.0) / (1 + exp(1.0)) approx 0.7310586
    """
    conv = GATv2Conv(
        in_channels=(1, 1),
        out_channels=1,
        heads=1,
        concat=False,
        edge_dim=1,
        add_self_loops=False,
        bias=False,
    )
    conv.eval()

    conv.lin_l.weight.data.fill_(1.0)
    conv.lin_r.weight.data.fill_(1.0)
    conv.lin_edge.weight.data.fill_(1.0)
    conv.att.data.fill_(1.0)

    x_src = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
    x_dst = torch.tensor([[0.0]], dtype=torch.float32)
    edge_index = torch.tensor([[0, 1], [0, 0]], dtype=torch.long)
    edge_attr = torch.tensor([[1.0], [2.0]], dtype=torch.float32)

    with torch.no_grad():
        out, (_, alpha) = conv(
            (x_src, x_dst), edge_index, edge_attr, return_attention_weights=True
        )

    e1 = math.exp(1.0)
    expected_alpha_0 = 1.0 / (1.0 + e1)
    expected_alpha_1 = e1 / (1.0 + e1)

    assert torch.isclose(alpha[0, 0], torch.tensor(expected_alpha_0), atol=1e-5)
    assert torch.isclose(alpha[1, 0], torch.tensor(expected_alpha_1), atol=1e-5)
    assert not torch.equal(alpha[0], alpha[1])
    assert torch.isclose(out[0, 0], torch.tensor(1.0), atol=1e-5)


# ==============================================================================
# HeteroGAT Architecture & Invariant Tests
# ==============================================================================


def test_gat_forward_output_dimensions() -> None:
    """HeteroGAT forward pass must output (B, 64) for (h_user, h_src_host, h_dst_host)."""
    subgraph = _build_test_subgraph(batch_size=4)
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)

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
    model = HeteroGAT(hidden_dim=64, num_layers=2)

    node_emb = model.encode_nodes(subgraph)

    assert set(node_emb.keys()) == {NODE_USER, NODE_HOST}
    assert node_emb[NODE_USER].shape == (7, 64)
    assert node_emb[NODE_HOST].shape == (12, 64)


def test_relation_specific_parameters_are_distinct() -> None:
    """Parameters of the six relation operators must be distinct."""
    model = HeteroGAT(hidden_dim=64, num_layers=2)
    layer0_convs = model.layers[0].hetero_conv.convs

    weights: list[torch.Tensor] = [
        layer0_convs[rel].lin_l.weight for rel in ALL_RELATIONS
    ]

    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            assert not torch.equal(weights[i], weights[j]), (
                f"Weights for relations {ALL_RELATIONS[i]} and {ALL_RELATIONS[j]} are identical"
            )


def test_attention_coefficients_are_normalized() -> None:
    """Attention coefficients must sum to 1.0 across incoming neighbors for each head."""
    subgraph = _build_test_subgraph()
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        att_dict = model.get_attention_weights(subgraph, layer_idx=0)

    for rel, (edge_index, alpha) in att_dict.items():
        assert alpha.dim() == 2
        assert alpha.size(1) == 4  # 4 heads
        dst_nodes = edge_index[1]
        unique_dsts = torch.unique(dst_nodes)
        for d in unique_dsts:
            mask = dst_nodes == d
            sums = alpha[mask].sum(dim=0)
            assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), (
                f"Attention weights for destination node {d.item()} in relation {rel} "
                f"do not sum to 1: {sums.tolist()}"
            )


def test_attention_coefficients_are_finite() -> None:
    """Attention weights must not contain NaNs or Infs."""
    subgraph = _build_test_subgraph()
    model = HeteroGAT(hidden_dim=64, num_layers=2)
    model.eval()

    with torch.no_grad():
        att_dict = model.get_attention_weights(subgraph, layer_idx=0)

    for rel, (_, alpha) in att_dict.items():
        assert not torch.isnan(alpha).any(), f"NaN in attention weights for {rel}"
        assert not torch.isinf(alpha).any(), f"Inf in attention weights for {rel}"


def test_edge_attributes_influence_attention_coefficients() -> None:
    """Modifying dynamic edge attributes must change attention coefficients."""
    subgraph_a = _build_test_subgraph(populate_all_relations=True)
    subgraph_b = _build_test_subgraph(populate_all_relations=True)

    # Perturb edge attributes in subgraph_b
    subgraph_b.subgraph_data[REL_R1].edge_attr = (
        subgraph_a.subgraph_data[REL_R1].edge_attr + 50.0
    )

    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        att_a = model.get_attention_weights(subgraph_a, layer_idx=0)[REL_R1][1]
        att_b = model.get_attention_weights(subgraph_b, layer_idx=0)[REL_R1][1]

    assert not torch.equal(att_a, att_b), (
        "Attention weights did not change with perturbed edge attr"
    )


def test_edge_attributes_influence_message_outputs() -> None:
    """Modifying dynamic edge attributes must change final model output embeddings."""
    subgraph_a = _build_test_subgraph(populate_all_relations=True)
    subgraph_b = _build_test_subgraph(populate_all_relations=True)

    subgraph_b.subgraph_data[REL_R1].edge_attr = (
        subgraph_a.subgraph_data[REL_R1].edge_attr + 50.0
    )

    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        h_u_a, h_s_a, h_d_a = model(subgraph_a)
        h_u_b, h_s_b, h_d_b = model(subgraph_b)

    assert not torch.equal(h_s_a, h_s_b)


def test_edge_projection_gradients_are_nonzero() -> None:
    """Gradients must flow into the shared edge encoder during backprop."""
    subgraph = _build_test_subgraph()
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)
    w = torch.linspace(0.1, 1.0, 64)
    loss = (h_u @ w).sum() + (h_s @ w).sum() + (h_d @ w).sum()
    loss.backward()

    edge_lin_weight = model.edge_encoder[0].weight
    assert edge_lin_weight.grad is not None
    assert (edge_lin_weight.grad != 0.0).any()
    assert not torch.isnan(edge_lin_weight.grad).any()


def test_node_projection_gradients_are_nonzero() -> None:
    """Gradients must flow into user_proj and host_proj during backprop."""
    subgraph = _build_test_subgraph()
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)
    loss = h_u.sum() + h_s.sum() + h_d.sum()
    loss.backward()

    assert model.user_proj[0].weight.grad is not None
    assert (model.user_proj[0].weight.grad != 0.0).any()
    assert model.host_proj[0].weight.grad is not None
    assert (model.host_proj[0].weight.grad != 0.0).any()


def test_relation_attention_parameters_receive_gradients() -> None:
    """Attention parameters (att, lin_l, lin_r, lin_edge) must receive non-zero gradients."""
    subgraph = _build_test_subgraph()
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)

    h_u, h_s, h_d = model(subgraph)
    w = torch.linspace(0.1, 1.0, 64)
    loss = (h_u @ w).sum() + (h_s @ w).sum() + (h_d @ w).sum()
    loss.backward()

    layer0_convs = model.layers[0].hetero_conv.convs
    for rel in ALL_RELATIONS:
        conv = layer0_convs[rel]
        assert conv.att.grad is not None
        assert (conv.att.grad != 0.0).any(), f"Relation {rel} att.grad is zero"
        assert conv.lin_l.weight.grad is not None
        assert (conv.lin_l.weight.grad != 0.0).any()
        assert conv.lin_r.weight.grad is not None
        assert (conv.lin_r.weight.grad != 0.0).any()
        assert conv.lin_edge.weight.grad is not None
        assert (conv.lin_edge.weight.grad != 0.0).any()


def test_correct_multihead_concatenation_layer1() -> None:
    """Layer 1 must concatenate 4 heads of dimension 16 into 64 dimensions."""
    model = HeteroGAT(hidden_dim=64, num_layers=2)
    layer1 = model.layers[0]

    assert layer1.concat is True
    assert layer1.heads == 4
    assert layer1.head_dim == 16
    assert layer1.head_proj is None


def test_correct_multihead_averaging_projection_layer2() -> None:
    """Layer 2 must average 4 heads to 16 dimensions and project to 64 dimensions."""
    model = HeteroGAT(hidden_dim=64, num_layers=2)
    layer2 = model.layers[1]

    assert layer2.concat is False
    assert layer2.heads == 4
    assert layer2.head_dim == 16
    assert layer2.head_proj is not None
    assert layer2.head_proj[NODE_USER].in_features == 16
    assert layer2.head_proj[NODE_USER].out_features == 64
    assert layer2.head_proj[NODE_HOST].in_features == 16
    assert layer2.head_proj[NODE_HOST].out_features == 64


def test_root_transformation_applied_once() -> None:
    """Root self-transformation must be applied once per node type, not once per relation."""
    layer = HeteroGATLayer(in_dim=64, out_dim=64, heads=4, head_dim=16, concat=True)
    # The GATv2Convs in hetero_conv must have add_self_loops=False and bias=False
    for _rel, conv in layer.hetero_conv.convs.items():
        assert conv.add_self_loops is False
        assert conv.bias is None
    # self_proj is on the layer, not on the individual relation convs
    assert NODE_USER in layer.self_proj
    assert NODE_HOST in layer.self_proj


def test_zero_degree_node_behavior() -> None:
    """Zero-degree nodes must evaluate safely from residual self-projection without NaNs."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    # Node 0 has incoming edge in R1, Node 1 has 0 incoming edges
    subgraph.subgraph_data[REL_R1].edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    subgraph.subgraph_data[REL_R1].edge_attr = torch.randn((1, EDGE_FEATURE_DIM))

    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    h_u, h_s, h_d = model(subgraph)

    assert not torch.isnan(h_u).any()
    assert not torch.isnan(h_s).any()
    assert not torch.isnan(h_d).any()


def test_empty_relation_handling() -> None:
    """Subgraph where some relations have zero edges executes cleanly without NaNs."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    subgraph.subgraph_data[REL_R1].edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    subgraph.subgraph_data[REL_R1].edge_attr = torch.randn((2, EDGE_FEATURE_DIM))

    model = HeteroGAT(hidden_dim=64, num_layers=2)
    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(h_u).any()


def test_fully_empty_graph_behavior() -> None:
    """Subgraph where all relations are empty executes with valid representations."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    model = HeteroGAT(hidden_dim=64, num_layers=2)

    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (subgraph.batch_size, 64)
    assert not torch.isnan(h_u).any()
    assert not torch.isnan(h_s).any()
    assert not torch.isnan(h_d).any()


def test_cold_start_entity_behavior() -> None:
    """Cold-start entities with all-zero structural features produce valid normalized embeddings."""
    subgraph = _build_test_subgraph(populate_all_relations=False)
    subgraph.subgraph_data[NODE_USER].x.fill_(0.0)
    subgraph.subgraph_data[NODE_HOST].x.fill_(0.0)

    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    h_u, h_s, h_d = model(subgraph)
    assert not torch.isnan(h_u).any()
    assert not (h_u == 0.0).all()


def test_no_self_loops_inserted() -> None:
    """HeteroGAT must never augment edge_index with self-loops."""
    subgraph = _build_test_subgraph()
    orig_r1 = subgraph.subgraph_data[REL_R1].edge_index.clone()

    model = HeteroGAT(hidden_dim=64, num_layers=2)
    _ = model(subgraph)

    assert torch.equal(subgraph.subgraph_data[REL_R1].edge_index, orig_r1)
    for layer in model.layers:
        for conv in layer.hetero_conv.convs.values():
            assert conv.add_self_loops is False


def test_bipartite_dimensions() -> None:
    """HeteroGATLayer must support bipartite dimension tuples (in_src, in_dst)."""
    layer = HeteroGATLayer(in_dim=64, out_dim=64, heads=4, head_dim=16, concat=True)
    x_dict = {
        NODE_USER: torch.randn((4, 64)),
        NODE_HOST: torch.randn((7, 64)),
    }
    edge_index_dict = {
        rel: torch.tensor([[0, 1], [1, 2]], dtype=torch.long) for rel in ALL_RELATIONS
    }
    edge_attr_dict = {
        rel: torch.randn((2, 16)) for rel in ALL_RELATIONS
    }

    out = layer(x_dict, edge_index_dict, edge_attr_dict)
    assert out[NODE_USER].shape == (4, 64)
    assert out[NODE_HOST].shape == (7, 64)


def test_seed_embedding_extraction_correctness() -> None:
    """Event representations match exact gathered rows from full node embedding matrices."""
    subgraph = _build_test_subgraph(batch_size=3)
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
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
    """HeteroGAT output passes into TripartiteEventScoringHead under Decision A10."""
    subgraph = _build_test_subgraph(batch_size=4)
    encoder = HeteroGAT(hidden_dim=64, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=64)

    h_u, h_s, h_d = encoder(subgraph)
    score = head(h_u, h_s, h_d)

    assert score.shape == (4, 1)
    assert not torch.isnan(score).any()


def test_end_to_end_hetero_gnn_event_scorer() -> None:
    """HeteroGNNEventScorer composes HeteroGAT with TripartiteEventScoringHead."""
    subgraph = _build_test_subgraph(batch_size=5)
    encoder = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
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

    encoder = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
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
    model1 = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.1)
    model1.eval()

    torch.manual_seed(999)
    model2 = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.1)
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
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        orig_out = model(subgraph)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    fresh_model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)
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

    user_x_orig = subgraph.subgraph_data[NODE_USER].x.clone()
    host_x_orig = subgraph.subgraph_data[NODE_HOST].x.clone()
    r1_idx_orig = subgraph.subgraph_data[REL_R1].edge_index.clone()
    r1_attr_orig = subgraph.subgraph_data[REL_R1].edge_attr.clone()

    model = HeteroGAT(hidden_dim=64, num_layers=2)
    _ = model(subgraph)

    assert torch.equal(subgraph.subgraph_data[NODE_USER].x, user_x_orig)
    assert torch.equal(subgraph.subgraph_data[NODE_HOST].x, host_x_orig)
    assert torch.equal(subgraph.subgraph_data[REL_R1].edge_index, r1_idx_orig)
    assert torch.equal(subgraph.subgraph_data[REL_R1].edge_attr, r1_attr_orig)


def test_non_finite_input_rejection() -> None:
    """Model rejects non-finite features (NaN or Inf)."""
    model = HeteroGAT(hidden_dim=64)

    subgraph_nan = _build_test_subgraph()
    subgraph_nan.subgraph_data[NODE_USER].x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        model(subgraph_nan)

    subgraph_inf = _build_test_subgraph()
    subgraph_inf.subgraph_data[REL_R1].edge_attr[0, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        model(subgraph_inf)


def test_invalid_dimension_rejection() -> None:
    """Model rejects invalid node or edge feature dimensions."""
    model = HeteroGAT(hidden_dim=64)

    subgraph_bad_dim = _build_test_subgraph()
    subgraph_bad_dim.subgraph_data[NODE_USER].x = torch.randn((5, 10))
    with pytest.raises(ValueError, match="Expected user feature dim 4"):
        model(subgraph_bad_dim)


# ==============================================================================
# Bounded Performance Benchmark (Section 9)
# ==============================================================================


def test_bounded_performance_runtime_and_memory() -> None:
    """Benchmark forward and backward runtime and memory on CPU and GPU (RTX 3050).

    Target: Peak VRAM < 1.2 GB (safety ceiling 3.5 GB).
    """
    subgraph = _build_test_subgraph(num_users=200, num_hosts=500, batch_size=64)
    model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0)

    # 1. CPU profiling
    t0 = time.perf_counter()
    h_u, h_s, h_d = model(subgraph)
    forward_cpu_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    loss = h_u.sum() + h_s.sum() + h_d.sum()
    loss.backward()
    backward_cpu_ms = (time.perf_counter() - t0) * 1000.0

    assert forward_cpu_ms < 500.0, f"CPU forward pass too slow: {forward_cpu_ms:.2f} ms"
    assert backward_cpu_ms < 1000.0, f"CPU backward pass too slow: {backward_cpu_ms:.2f} ms"

    # 2. GPU profiling (if CUDA available on RTX 3050)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)

        gpu_model = HeteroGAT(hidden_dim=64, num_layers=2, dropout=0.0).to(device)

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
        gpu_loss = gpu_u.sum() + gpu_s.sum() + gpu_d.sum()
        gpu_loss.backward()
        torch.cuda.synchronize(device)
        backward_gpu_ms = (time.perf_counter() - t0) * 1000.0

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        # Target verification: peak VRAM well under 1200 MB (1.2 GB target)
        assert peak_vram_mb < 500.0, f"Peak VRAM exceeded threshold: {peak_vram_mb:.2f} MB"
        assert forward_gpu_ms < 200.0, f"GPU forward too slow: {forward_gpu_ms:.2f} ms"
        assert backward_gpu_ms < 300.0, f"GPU backward too slow: {backward_gpu_ms:.2f} ms"
