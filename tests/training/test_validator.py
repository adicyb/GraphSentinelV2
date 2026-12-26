"""Unit tests for validation loop and alert-budget evaluation."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.collator import TemporalTrainingBatch
from graphsentinel.training.validator import ValidationEvaluator
from graphsentinel.utils.chronological import VAL_START_TIME


def _make_val_batch(query_time: float = float(VAL_START_TIME) + 100.0) -> TemporalTrainingBatch:
    data = HeteroData()
    data["user"].x = torch.ones((2, 4))
    data["host"].x = torch.ones((3, 4))
    data["user"].node_id = torch.tensor([10, 20])
    data["host"].node_id = torch.tensor([100, 200, 300])

    rel = ("user", "logon_to", "host")
    data[rel].edge_index = torch.tensor([[0, 1], [0, 1]])
    data[rel].edge_attr = torch.zeros((2, 4))

    subgraph = CausalNeighborSubgraph(
        subgraph_data=data,
        seed_node_dict={"user": torch.tensor([0]), "host": torch.tensor([0, 1])},
        batch_size=1,
        query_time=query_time,
        tracker_instance_id="dummy_val",
        committed_generation=1,
        fanout=[5, 5],
        seed=42,
    )

    anchor = TrainingAnchor(
        query_time=query_time,
        user="U1",
        src_host="C1",
        dst_host="C2",
        user_id=10,
        src_host_id=100,
        dst_host_id=200,
        event_id="e_val_1",
    )

    return TemporalTrainingBatch(
        anchor_events=(anchor,),
        query_time=query_time,
        batch_size=1,
        num_negatives=1,
        pos_triples=torch.tensor([[0, 0, 1]]),
        neg_triples=torch.tensor([[0, 0, 2]]),
        pos_global_triples=torch.tensor([[10, 100, 200]]),
        neg_global_triples=torch.tensor([[10, 100, 300]]),
        subgraph=subgraph,
        corruption_modes=("dst_host",),
        metadata={},
    )


def test_validation_evaluates_without_gradients() -> None:
    """Validation evaluates in torch.no_grad mode without accumulating parameter gradients."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)
    validator = ValidationEvaluator()

    batch = _make_val_batch()

    # Zero all grads before validation
    for p in model.parameters():
        p.grad = None
    for p in head.parameters():
        p.grad = None

    val_res = validator.evaluate_validation(
        epoch=1,
        model=model,
        scoring_head=head,
        batches=[batch],
    )

    assert val_res.val_loss is not None
    assert torch.isfinite(torch.tensor(val_res.val_loss))

    # Assert no gradients were populated
    for p in model.parameters():
        assert p.grad is None
    for p in head.parameters():
        assert p.grad is None


def test_validation_rejects_out_of_bounds_events() -> None:
    """Events outside [691200, 1036800) trigger explicit ValueError."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)
    validator = ValidationEvaluator()

    # Pass training-time event into validation
    invalid_batch = _make_val_batch(query_time=100.0)

    with pytest.raises(ValueError, match="Validation time boundary violation"):
        validator.evaluate_validation(
            epoch=1,
            model=model,
            scoring_head=head,
            batches=[invalid_batch],
        )


def test_validation_budget_evaluation() -> None:
    """Validation computes Recall@K and reports under D4 authoritative denominator (266)."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)
    validator = ValidationEvaluator()

    batch = _make_val_batch()
    gt_key = (int(batch.query_time), "U1", "C1", "C2")

    val_res = validator.evaluate_validation(
        epoch=1,
        model=model,
        scoring_head=head,
        batches=[batch],
        val_ground_truth_keys={gt_key},
    )

    assert val_res.recall_at_50 is not None
    assert val_res.recall_at_100 is not None
    assert val_res.recall_at_500 is not None
    assert val_res.recall_at_1000 is not None
    assert val_res.report is not None
    assert val_res.report.total_partition_positives == 266  # D4 validation denominator
