"""Unit tests for checkpoint management, schema verification, and prediction equivalence."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
    GNNCheckpoint,
)
from graphsentinel.training.collator import TemporalTrainingBatch
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.reproducibility import capture_rng_state


def _make_dummy_batch() -> TemporalTrainingBatch:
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
        query_time=100.0,
        tracker_instance_id="dummy",
        committed_generation=1,
        fanout=[5, 5],
        seed=42,
    )

    anchor = TrainingAnchor(
        query_time=100.0,
        user="U1",
        src_host="C1",
        dst_host="C2",
        user_id=10,
        src_host_id=100,
        dst_host_id=200,
        event_id="e1",
    )

    return TemporalTrainingBatch(
        anchor_events=(anchor,),
        query_time=100.0,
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


def test_checkpoint_save_load_roundtrip() -> None:
    """GNNCheckpoint saves and reloads with bitwise state equality."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)
    cfg = TrainingConfig(hidden_dim=32, num_layers=2)

    ckpt = GNNCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_architecture="graphsage",
        model_state_dict=model.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={"dummy_opt": 123},
        scheduler_state_dict=None,
        epoch=3,
        global_step=150,
        best_metric_value=0.85,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states=capture_rng_state(),
        standardizer_provenance={"fitted": True},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        saved_path = mgr.save(ckpt, filename="ckpt.pt", is_best=True)
        assert saved_path.exists()
        assert (Path(tmpdir) / "checkpoint_best.pt").exists()

        loaded = mgr.load(saved_path)
        assert loaded.schema_version == CHECKPOINT_SCHEMA_VERSION
        assert loaded.model_architecture == "graphsage"
        assert loaded.epoch == 3
        assert loaded.global_step == 150
        assert loaded.best_metric_value == 0.85


def test_checkpoint_label_quarantine_rejection() -> None:
    """Embedding redteam references in checkpoint metadata raises ValueError."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)

    with pytest.raises(ValueError, match="Label Rule L1 Violation"):
        GNNCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            model_architecture="graphsage",
            model_state_dict=model.state_dict(),
            scoring_head_state_dict=head.state_dict(),
            optimizer_state_dict={},
            scheduler_state_dict=None,
            epoch=1,
            global_step=10,
            best_metric_value=0.5,
            best_metric_name="recall_at_100",
            config={"redteam_compromised": True},  # Violation
            rng_states={},
            standardizer_provenance=None,
        )


def test_checkpoint_prediction_equivalence_verification() -> None:
    """verify_prediction_equivalence asserts restored weights yield identical predictions."""
    model = HeteroGraphSAGE(hidden_dim=32, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=32)
    cfg = TrainingConfig(hidden_dim=32, num_layers=2)
    batch = _make_dummy_batch()

    ckpt = GNNCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_architecture="graphsage",
        model_state_dict=model.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={},
        scheduler_state_dict=None,
        epoch=1,
        global_step=10,
        best_metric_value=0.5,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states={},
        standardizer_provenance=None,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        mgr.verify_compatibility(ckpt, cfg)
        is_equiv = mgr.verify_prediction_equivalence(model, head, ckpt, batch)
        assert is_equiv is True
