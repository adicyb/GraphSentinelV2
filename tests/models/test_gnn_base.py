"""Unit and invariant tests for BaseHeteroGNN and TripartiteEventScoringHead.

Verifies Step 3.3.1 requirements:
- USER/HOST feature projection shapes
- Three-input scoring-head interface under Decision A10
- A10 rejection of additional event-level inputs (edge attributes, auxiliary features)
- Batch size and output shapes
- Empty batch behavior
- Cold-start embeddings (zero vectors produce valid, non-NaN normalized embeddings)
- Gradient propagation through projections and scoring head
- Edge-attribute encoder functionality and gradient flow
- Invalid dimensions and non-finite inputs
- Reproducibility
- Model serialization roundtrip
"""

from __future__ import annotations

import io

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.graph.schema import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    NODE_HOST,
    NODE_USER,
)
from graphsentinel.models.gnn_base import (
    BaseHeteroGNN,
    HeteroGNNEventScorer,
    TripartiteEventScoringHead,
)


class DummyHeteroGNN(BaseHeteroGNN):
    """Minimal concrete subclass of BaseHeteroGNN for unit testing base class behavior."""

    def forward(
        self,
        subgraph: CausalNeighborSubgraph,
        user_indices: torch.Tensor | None = None,
        src_host_indices: torch.Tensor | None = None,
        dst_host_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_dict = {
            NODE_USER: subgraph.subgraph_data[NODE_USER].x,
            NODE_HOST: subgraph.subgraph_data[NODE_HOST].x,
        }
        h_dict = self.project_node_features(x_dict)
        return self.extract_event_embeddings(
            h_dict,
            subgraph,
            user_indices=user_indices,
            src_host_indices=src_host_indices,
            dst_host_indices=dst_host_indices,
        )


def _make_dummy_subgraph(
    num_users: int = 5,
    num_hosts: int = 8,
    batch_size: int = 3,
) -> CausalNeighborSubgraph:
    """Helper to construct a valid CausalNeighborSubgraph for testing."""
    data = HeteroData()
    data[NODE_USER].x = torch.randn((num_users, NODE_FEATURE_DIM))
    data[NODE_USER].node_id = torch.arange(num_users, dtype=torch.long)
    data[NODE_HOST].x = torch.randn((num_hosts, NODE_FEATURE_DIM))
    data[NODE_HOST].node_id = torch.arange(num_hosts, dtype=torch.long)

    if batch_size > 0:
        seed_node_dict = {
            "user": torch.arange(batch_size, dtype=torch.long) % num_users,
            "host": torch.cat([
                torch.arange(batch_size, dtype=torch.long) % num_hosts,
                (torch.arange(batch_size, dtype=torch.long) + 1) % num_hosts,
            ]),
        }
    else:
        seed_node_dict = {
            "user": torch.empty(0, dtype=torch.long),
            "host": torch.empty(0, dtype=torch.long),
        }

    return CausalNeighborSubgraph(
        subgraph_data=data,
        seed_node_dict=seed_node_dict,
        batch_size=batch_size,
        query_time=100.0,
        tracker_instance_id="dummy_tracker",
        committed_generation=1,
        fanout=[15, 10],
        seed=42,
    )


# ==============================================================================
# BaseHeteroGNN Projection & Encoding Tests
# ==============================================================================


def test_user_host_feature_projection_shapes() -> None:
    """Verify that USER and HOST feature projections produce correct hidden dimensions."""
    hidden_dim = 64
    model = DummyHeteroGNN(hidden_dim=hidden_dim, dropout=0.0)

    num_users = 10
    num_hosts = 15
    x_dict = {
        NODE_USER: torch.randn((num_users, NODE_FEATURE_DIM)),
        NODE_HOST: torch.randn((num_hosts, NODE_FEATURE_DIM)),
    }

    out = model.project_node_features(x_dict)

    assert NODE_USER in out
    assert NODE_HOST in out
    assert out[NODE_USER].shape == (num_users, hidden_dim)
    assert out[NODE_HOST].shape == (num_hosts, hidden_dim)

    # Test non-default hidden dimensions (e.g. 128)
    model_128 = DummyHeteroGNN(hidden_dim=128, dropout=0.0)
    out_128 = model_128.project_node_features(x_dict)
    assert out_128[NODE_USER].shape == (num_users, 128)
    assert out_128[NODE_HOST].shape == (num_hosts, 128)


def test_edge_attribute_encoding_shapes() -> None:
    """Verify that dynamic edge-attribute encoder outputs correct shape (E, edge_embed_dim)."""
    model = DummyHeteroGNN(edge_embed_dim=16, dropout=0.0)
    num_edges = 25
    edge_attr = torch.randn((num_edges, EDGE_FEATURE_DIM))

    encoded = model.encode_edge_attributes(edge_attr)
    assert encoded.shape == (num_edges, 16)

    # Empty edge tensor handling
    empty_edge = torch.empty((0, EDGE_FEATURE_DIM))
    encoded_empty = model.encode_edge_attributes(empty_edge)
    assert encoded_empty.shape == (0, 16)


def test_cold_start_embeddings() -> None:
    """Cold-start entities with all-zero structural features produce valid embeddings."""
    model = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    zero_feats = torch.zeros((3, NODE_FEATURE_DIM))

    x_dict = {
        NODE_USER: zero_feats,
        NODE_HOST: zero_feats,
    }
    out = model.project_node_features(x_dict)

    for ntype in [NODE_USER, NODE_HOST]:
        emb = out[ntype]
        assert not torch.isnan(emb).any()
        assert not torch.isinf(emb).any()
        # Because of LayerNorm and bias, the projected vectors should not be all zeros
        assert not (emb == 0.0).all()
        # LayerNorm ensures approx zero mean and unit variance across hidden dimension
        assert torch.allclose(emb.mean(dim=-1), torch.zeros(3), atol=1e-5)


def test_gradient_propagation_through_projections() -> None:
    """Gradients must flow backward through user_proj, host_proj, and edge_encoder."""
    model = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    user_x = torch.randn((4, NODE_FEATURE_DIM), requires_grad=True)
    host_x = torch.randn((6, NODE_FEATURE_DIM), requires_grad=True)
    edge_attr = torch.randn((8, EDGE_FEATURE_DIM), requires_grad=True)

    h_dict = model.project_node_features({NODE_USER: user_x, NODE_HOST: host_x})
    e_encoded = model.encode_edge_attributes(edge_attr)

    loss = h_dict[NODE_USER].sum() + h_dict[NODE_HOST].sum() + e_encoded.sum()
    loss.backward()

    # Leaf tensors receive gradients
    assert user_x.grad is not None and not torch.isnan(user_x.grad).any()
    assert host_x.grad is not None and not torch.isnan(host_x.grad).any()
    assert edge_attr.grad is not None and not torch.isnan(edge_attr.grad).any()

    # Model parameters receive gradients
    for param in model.user_proj.parameters():
        assert param.grad is not None
    for param in model.host_proj.parameters():
        assert param.grad is not None
    for param in model.edge_encoder.parameters():
        assert param.grad is not None


def test_empty_batch_behavior_encoder() -> None:
    """Encoder returns empty tensors of shape (0, hidden_dim) on empty batch (B=0)."""
    model = DummyHeteroGNN(hidden_dim=64)
    subgraph = _make_dummy_subgraph(num_users=0, num_hosts=0, batch_size=0)

    h_u, h_s, h_d = model(subgraph)

    assert h_u.shape == (0, 64)
    assert h_s.shape == (0, 64)
    assert h_d.shape == (0, 64)


# ==============================================================================
# TripartiteEventScoringHead Tests (Decision A10)
# ==============================================================================


def test_three_input_scoring_head_interface() -> None:
    """Scoring head receives strictly three entity embeddings (h_user, h_src_host, h_dst_host)."""
    head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    b = 8
    h_u = torch.randn((b, 64))
    h_s = torch.randn((b, 64))
    h_d = torch.randn((b, 64))

    score = head(h_u, h_s, h_d)

    assert isinstance(score, torch.Tensor)
    assert score.shape == (b, 1)


def test_a10_rejection_of_additional_event_level_inputs() -> None:
    """Passing edge attributes or auxiliary attributes to scoring head raises TypeError."""
    head = TripartiteEventScoringHead(hidden_dim=64)
    h_u = torch.randn((4, 64))
    h_s = torch.randn((4, 64))
    h_d = torch.randn((4, 64))
    edge_attr = torch.randn((4, 16))

    # Rejection of extra positional argument
    with pytest.raises(TypeError, match="Decision A10 Violation"):
        head(h_u, h_s, h_d, edge_attr)

    # Rejection of extra keyword argument
    with pytest.raises(TypeError, match="Decision A10 Violation"):
        head(h_u, h_s, h_d, edge_attr=edge_attr)

    with pytest.raises(TypeError, match="Decision A10 Violation"):
        head(h_u, h_s, h_d, auxiliary_features=torch.randn((4, 5)))


def test_batch_sizes_and_output_shapes() -> None:
    """Verify output shapes across different batch sizes B in [1, 7, 32, 128]."""
    head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)

    for b in [1, 7, 32, 128]:
        h_u = torch.randn((b, 64))
        h_s = torch.randn((b, 64))
        h_d = torch.randn((b, 64))
        out = head(h_u, h_s, h_d)
        assert out.shape == (b, 1)


def test_empty_batch_behavior_scoring_head() -> None:
    """Empty batch inputs of shape (0, hidden_dim) produce empty output of shape (0, 1)."""
    head = TripartiteEventScoringHead(hidden_dim=64)
    h_u = torch.empty((0, 64))
    h_s = torch.empty((0, 64))
    h_d = torch.empty((0, 64))

    out = head(h_u, h_s, h_d)
    assert out.shape == (0, 1)


def test_gradient_propagation_through_scoring_head() -> None:
    """Gradients flow cleanly through scoring head to all three entity embedding inputs."""
    head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    h_u = torch.randn((5, 64), requires_grad=True)
    h_s = torch.randn((5, 64), requires_grad=True)
    h_d = torch.randn((5, 64), requires_grad=True)

    score = head(h_u, h_s, h_d)
    loss = score.sum()
    loss.backward()

    assert h_u.grad is not None and not torch.isnan(h_u.grad).any()
    assert h_s.grad is not None and not torch.isnan(h_s.grad).any()
    assert h_d.grad is not None and not torch.isnan(h_d.grad).any()

    # Weights receive gradients
    assert head.fc1.weight.grad is not None
    assert head.fc2.weight.grad is not None


def test_scoring_head_dimension_mismatch_validation() -> None:
    """Scoring head rejects mismatched batch dimensions, hidden dimensions, and non-2D tensors."""
    head = TripartiteEventScoringHead(hidden_dim=64)

    # 1. Batch size mismatch
    with pytest.raises(ValueError, match="Batch size mismatch"):
        head(torch.randn((4, 64)), torch.randn((5, 64)), torch.randn((4, 64)))

    # 2. Hidden dimension mismatch
    with pytest.raises(ValueError, match="Hidden dimension mismatch"):
        head(torch.randn((4, 32)), torch.randn((4, 64)), torch.randn((4, 64)))

    # 3. Non-2D tensor (1D or 3D)
    with pytest.raises(ValueError, match="All input embeddings must be 2D tensors"):
        head(torch.randn(64), torch.randn(64), torch.randn(64))

    # 4. Non-tensor input
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        head([[1.0] * 64], torch.randn((1, 64)), torch.randn((1, 64)))  # type: ignore[arg-type]


def test_non_finite_input_rejection() -> None:
    """Scoring head and projections reject NaN and Inf inputs."""
    head = TripartiteEventScoringHead(hidden_dim=64)
    model = DummyHeteroGNN(hidden_dim=64)

    nan_tensor = torch.full((3, 64), float("nan"))
    inf_tensor = torch.full((3, 64), float("inf"))
    valid_tensor = torch.randn((3, 64))

    with pytest.raises(ValueError, match="Non-finite values.*NaN"):
        head(nan_tensor, valid_tensor, valid_tensor)

    with pytest.raises(ValueError, match="Non-finite values.*Inf"):
        head(valid_tensor, inf_tensor, valid_tensor)

    # Projections reject NaN/Inf
    with pytest.raises(ValueError, match="Non-finite values"):
        model.project_node_features({NODE_USER: torch.full((2, NODE_FEATURE_DIM), float("nan"))})

    with pytest.raises(ValueError, match="Non-finite values"):
        model.encode_edge_attributes(torch.full((2, EDGE_FEATURE_DIM), float("inf")))


# ==============================================================================
# HeteroGNNEventScorer Integration Tests
# ==============================================================================


def test_hetero_gnn_event_scorer_forward_and_predict() -> None:
    """HeteroGNNEventScorer composes encoder and scoring head with correct score directions."""
    encoder = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    scorer = HeteroGNNEventScorer(encoder=encoder)

    subgraph = _make_dummy_subgraph(num_users=6, num_hosts=8, batch_size=4)

    scores = scorer(subgraph)
    assert scores.shape == (4, 1)

    # Anomaly score direction: A(e) = -S(e)
    anomaly_scores = scorer.predict_anomaly_scores(subgraph)
    assert anomaly_scores.shape == (4, 1)
    assert torch.allclose(anomaly_scores, -scores)


def test_scorer_rejection_of_invalid_components() -> None:
    """HeteroGNNEventScorer validates that encoder is BaseHeteroGNN and dimensions match."""
    class NotAnEncoder(nn.Module):
        pass

    with pytest.raises(TypeError, match="must be an instance of BaseHeteroGNN"):
        HeteroGNNEventScorer(encoder=NotAnEncoder())  # type: ignore[arg-type]

    # Mismatched hidden_dim between encoder and scoring head
    encoder = DummyHeteroGNN(hidden_dim=64)
    head_128 = TripartiteEventScoringHead(hidden_dim=128)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        HeteroGNNEventScorer(encoder=encoder, scoring_head=head_128)


# ==============================================================================
# Reproducibility & Serialization Tests
# ==============================================================================


def test_model_reproducibility() -> None:
    """Two instances initialized with the same random seed produce bitwise identical scores."""
    torch.manual_seed(12345)
    model1 = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    head1 = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    scorer1 = HeteroGNNEventScorer(model1, head1)

    torch.manual_seed(12345)
    model2 = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    head2 = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    scorer2 = HeteroGNNEventScorer(model2, head2)

    subgraph = _make_dummy_subgraph(batch_size=5)

    with torch.no_grad():
        score1 = scorer1(subgraph)
        score2 = scorer2(subgraph)

    assert torch.equal(score1, score2)


def test_model_serialization_roundtrip() -> None:
    """Save state_dict to buffer and reload; verify bitwise output equivalence."""
    encoder = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    scorer = HeteroGNNEventScorer(encoder, head)

    subgraph = _make_dummy_subgraph(batch_size=6)

    scorer.eval()
    with torch.no_grad():
        orig_score = scorer(subgraph)

    buffer = io.BytesIO()
    torch.save(scorer.state_dict(), buffer)
    buffer.seek(0)

    # Fresh model instance
    fresh_encoder = DummyHeteroGNN(hidden_dim=64, dropout=0.0)
    fresh_head = TripartiteEventScoringHead(hidden_dim=64, dropout=0.0)
    fresh_scorer = HeteroGNNEventScorer(fresh_encoder, fresh_head)

    fresh_scorer.load_state_dict(torch.load(buffer, weights_only=True))
    fresh_scorer.eval()

    with torch.no_grad():
        reloaded_score = fresh_scorer(subgraph)

    assert torch.equal(orig_score, reloaded_score)
