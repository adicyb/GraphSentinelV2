"""Comprehensive unit and integration tests for shared GNN training engine."""

from __future__ import annotations

import tempfile

import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.collator import TemporalTrainingBatch
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine


def _make_training_batch(
    query_time: float = 100.0, num_negatives: int = 1
) -> TemporalTrainingBatch:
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
        tracker_instance_id="dummy_train",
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
        event_id="e_train_1",
    )

    if num_negatives == 1:
        neg_triples = torch.tensor([[0, 0, 2]])
        neg_global = torch.tensor([[10, 100, 300]])
    else:
        neg_triples = torch.tensor([[[0, 0, 2]] * num_negatives])
        neg_global = torch.tensor([[[10, 100, 300]] * num_negatives])

    return TemporalTrainingBatch(
        anchor_events=(anchor,),
        query_time=query_time,
        batch_size=1,
        num_negatives=num_negatives,
        pos_triples=torch.tensor([[0, 0, 1]]),
        neg_triples=neg_triples,
        pos_global_triples=torch.tensor([[10, 100, 200]]),
        neg_global_triples=neg_global,
        subgraph=subgraph,
        corruption_modes=("dst_host",),
        metadata={},
    )


def test_engine_graphsage_train_step() -> None:
    """GraphSAGE executes forward, loss, backward, and updates parameters."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            num_layers=2,
            batch_size=1,
            num_negatives=1,
            gradient_accumulation_steps=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)

        param_before = next(engine.model.parameters()).clone()
        batch = _make_training_batch(num_negatives=1)

        loss, stepped = engine.train_batch(batch, is_final_in_epoch=True)

        assert stepped is True
        assert loss > 0.0
        param_after = next(engine.model.parameters())
        assert not torch.equal(param_before, param_after)


def test_engine_gat_train_step_multiple_negatives() -> None:
    """GAT executes forward, loss, backward with K=3 negatives and updates parameters."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="gat",
            hidden_dim=32,
            num_layers=2,
            heads=2,
            head_dim=16,
            batch_size=1,
            num_negatives=3,
            gradient_accumulation_steps=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)

        param_before = next(engine.model.parameters()).clone()
        batch = _make_training_batch(num_negatives=3)

        loss, stepped = engine.train_batch(batch, is_final_in_epoch=True)

        assert stepped is True
        assert loss > 0.0
        param_after = next(engine.model.parameters())
        assert not torch.equal(param_before, param_after)


def test_engine_loss_orientation_semantics() -> None:
    """Observed anchor receives higher compatibility score than unobserved candidates."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)

        # In MarginRankingLoss: L = max(0, gamma - S(pos) + S(neg))
        # When S(pos) is large and S(neg) is small, loss is 0.0
        s_pos = torch.tensor([[10.0]])
        s_neg = torch.tensor([[1.0]])
        loss_satisfied = engine.loss_fn(s_pos, s_neg)
        assert loss_satisfied.item() == 0.0

        # When S(pos) is small and S(neg) is large, loss is positive
        s_pos_low = torch.tensor([[1.0]])
        s_neg_high = torch.tensor([[5.0]])
        loss_violated = engine.loss_fn(s_pos_low, s_neg_high)
        assert loss_violated.item() > 0.0


def test_engine_gradient_accumulation_and_partial_handling() -> None:
    """Gradient accumulation delays step until accum_steps or final batch."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)
        batch = _make_training_batch()

        # Step 1: accumulate
        _, stepped1 = engine.train_batch(batch, is_final_in_epoch=False)
        assert not stepped1

        # Step 2: accumulate
        _, stepped2 = engine.train_batch(batch, is_final_in_epoch=False)
        assert not stepped2

        # Step 3 with is_final_in_epoch=True: triggers step with partial accumulation
        _, stepped3 = engine.train_batch(batch, is_final_in_epoch=True)
        assert stepped3
        assert engine.opt_manager.total_optimizer_steps == 1


def test_engine_standardizer_immutability() -> None:
    """Fitted EdgeFeatureStandardizer remains strictly frozen during training."""
    with tempfile.TemporaryDirectory() as tmpdir:
        from graphsentinel.graph.schema import REL_R1
        standardizer = EdgeFeatureStandardizer()
        standardizer.update(REL_R1, torch.ones((2, 4)), query_time=100.0)
        standardizer.finalize()

        mean_before = standardizer.mean_user__logon_to__host.clone()
        std_before = standardizer.std_user__logon_to__host.clone()

        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg, edge_standardizer=standardizer)
        batch = _make_training_batch()

        _ = engine.train_batch(batch, is_final_in_epoch=True)

        # Verify standardizer parameters/buffers did not change
        assert torch.equal(mean_before, standardizer.mean_user__logon_to__host)
        assert torch.equal(std_before, standardizer.std_user__logon_to__host)


def test_engine_checkpoint_resume_and_fit() -> None:
    """Engine runs multi-epoch fit, saves checkpoints, and resumes seamlessly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            num_epochs=2,
            gradient_accumulation_steps=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)

        batch = _make_training_batch()
        result = engine.fit(
            train_batch_generator_fn=lambda ep: [batch],
            val_batch_generator_fn=None,
        )

        assert result.total_epochs_trained == 2
        assert result.latest_checkpoint_path is not None
        assert result.latest_checkpoint_path.exists()

        # Resume with new engine instance
        cfg_resume = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            num_epochs=4,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(result.latest_checkpoint_path),
        )
        engine_resumed = GNNTrainingEngine(config=cfg_resume)
        assert engine_resumed.current_epoch == 2
        assert engine_resumed.global_step == 2

        result_resumed = engine_resumed.fit(train_batch_generator_fn=lambda ep: [batch])
        assert result_resumed.total_epochs_trained == 4
        assert engine_resumed.current_epoch == 4
        assert engine_resumed.global_step == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on host")
def test_engine_cuda_execution() -> None:
    """Engine executes cleanly on CUDA device when available."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=32,
            device="cuda",
            checkpoint_dir=f"{tmpdir}/checkpoints",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(config=cfg)
        assert engine.device.type == "cuda"

        batch = _make_training_batch()
        loss, stepped = engine.train_batch(batch, is_final_in_epoch=True)
        assert stepped is True
        assert loss > 0.0
