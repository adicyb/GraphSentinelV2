"""Regression tests for Phase 4.4.1 checkpoint resume, reproducibility, and AMP scaler."""

from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.checkpoint import CheckpointManager
from graphsentinel.training.collator import TemporalTrainingBatch
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    set_seed,
)
from graphsentinel.utils.chronological import VAL_END_TIME, VAL_START_TIME


def _make_dummy_batch(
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
        tracker_instance_id="dummy",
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
        event_id="e1",
    )

    pos_triples = torch.tensor([[0, 0, 1]])
    neg_triples = torch.tensor([[0, 0, 2]] * num_negatives)
    pos_global = torch.tensor([[10, 100, 200]])
    neg_global = torch.tensor([[10, 100, 300]] * num_negatives)

    return TemporalTrainingBatch(
        anchor_events=(anchor,),
        query_time=query_time,
        batch_size=1,
        num_negatives=num_negatives,
        pos_triples=pos_triples,
        neg_triples=neg_triples,
        pos_global_triples=pos_global,
        neg_global_triples=neg_global,
        subgraph=subgraph,
        corruption_modes=("dst_host",),
        metadata={},
    )


def test_uninterrupted_vs_resumed_parameter_equivalence() -> None:
    """Uninterrupted training and interrupted-resumed training yield identical parameters."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Run 1: Uninterrupted 3 epochs
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp1:
        cfg1 = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=3,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp1}/ckpts",
            log_dir=f"{tmp1}/logs",
        )
        engine1 = GNNTrainingEngine(cfg1)
        batches1 = [_make_dummy_batch(10.0), _make_dummy_batch(20.0)]
        res1 = engine1.fit(train_batch_generator_fn=lambda ep: batches1)
        assert res1.total_epochs_trained == 3
        params_uninterrupted = [p.detach().clone() for p in engine1.model.parameters()]

    # Run 2: Interrupted after 1 epoch, resumed to complete 3 epochs
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp2:
        cfg2_a = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=1,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
        )
        engine2_a = GNNTrainingEngine(cfg2_a)
        batches2 = [_make_dummy_batch(10.0), _make_dummy_batch(20.0)]
        res2_a = engine2_a.fit(train_batch_generator_fn=lambda ep: batches2)
        assert res2_a.total_epochs_trained == 1
        ckpt_path = res2_a.latest_checkpoint_path

        # Resume engine with target total epochs = 3
        cfg2_b = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=3,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
            resume_checkpoint_path=str(ckpt_path),
        )
        engine2_b = GNNTrainingEngine(cfg2_b)
        assert engine2_b.current_epoch == 1
        assert engine2_b.global_step == engine2_a.global_step
        assert engine2_b.opt_manager.total_optimizer_steps == res2_a.total_optimizer_steps

        # Execute resumed fit: should train epochs 2 and 3
        res2_b = engine2_b.fit(train_batch_generator_fn=lambda ep: batches2)
        assert res2_b.total_epochs_trained == 3
        assert engine2_b.current_epoch == 3
        params_resumed = [p.detach().clone() for p in engine2_b.model.parameters()]

    # Assert exact parameter equivalence
    assert len(params_uninterrupted) == len(params_resumed)
    for p_unint, p_res in zip(params_uninterrupted, params_resumed, strict=True):
        assert torch.allclose(p_unint, p_res, atol=1e-5), (
            f"Param mismatch: max diff {(p_unint - p_res).abs().max().item():.6e}"
        )


def test_rng_restoration_all_runtimes() -> None:
    """RNG restoration preserves exact pseudo-random sequences across all runtimes."""
    set_seed(12345, deterministic=True)

    # Advance generators
    _ = random.random()
    _ = np.random.rand()
    _ = torch.rand(2, 2)
    if torch.cuda.is_available():
        _ = torch.randn(2, 2, device="cuda")

    saved_state = capture_rng_state()

    # Generate expected values
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_cpu = torch.rand(3)
    expected_cuda = (
        torch.randn(3, device="cuda") if torch.cuda.is_available() else None
    )

    # Mutate generators
    _ = random.random()
    _ = np.random.rand()
    _ = torch.rand(5)
    if torch.cuda.is_available():
        _ = torch.randn(5, device="cuda")

    # Restore state
    restore_rng_state(saved_state)

    # Verify identical draws
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert torch.equal(torch.rand(3), expected_cpu)
    if torch.cuda.is_available():
        assert torch.equal(torch.randn(3, device="cuda"), expected_cuda)


def test_resume_next_epoch_execution_and_target_completion() -> None:
    """Resumed fit begins at current_epoch + 1 and handles already-satisfied targets."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)
        batch = _make_dummy_batch()
        epochs_called: list[int] = []

        def batch_gen(ep: int):
            epochs_called.append(ep)
            return [batch]

        res = engine.fit(train_batch_generator_fn=batch_gen)
        assert res.total_epochs_trained == 2
        assert epochs_called == [1, 2]

        ckpt_path = res.latest_checkpoint_path

        # Case A: Resume with num_epochs = 4 -> trains epochs 3 and 4
        epochs_called_resumed: list[int] = []
        cfg_resume = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=4,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(ckpt_path),
        )
        engine_resumed = GNNTrainingEngine(cfg_resume)
        assert engine_resumed.current_epoch == 2

        res_resumed = engine_resumed.fit(
            train_batch_generator_fn=lambda ep: (epochs_called_resumed.append(ep), [batch])[1]
        )
        assert res_resumed.total_epochs_trained == 4
        assert engine_resumed.current_epoch == 4
        assert epochs_called_resumed == [3, 4]

        # Case B: Resume with num_epochs = 4 when current_epoch == 4 -> returns immediately
        epochs_called_noop: list[int] = []
        res_noop = engine_resumed.fit(
            train_batch_generator_fn=lambda ep: (epochs_called_noop.append(ep), [batch])[1]
        )
        assert res_noop.total_epochs_trained == 4
        assert epochs_called_noop == []


def test_amp_gradscaler_state_roundtrip() -> None:
    """AMP GradScaler state is saved in checkpoint and restored upon resumption."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for AMP GradScaler test")

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=1,
            use_amp=True,
            device="cuda",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)
        assert engine.use_amp is True
        assert engine.scaler is not None

        batch = _make_dummy_batch()
        res = engine.fit(train_batch_generator_fn=lambda ep: [batch])

        # Verify scaler_state_dict exists in saved checkpoint
        loaded = engine.checkpoints.load(res.latest_checkpoint_path)
        assert loaded.scaler_state_dict is not None
        assert "scale" in loaded.scaler_state_dict or len(loaded.scaler_state_dict) > 0

        # Resume engine and verify scaler state restored
        cfg_resume = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            use_amp=True,
            device="cuda",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(res.latest_checkpoint_path),
        )
        engine_resumed = GNNTrainingEngine(cfg_resume)
        assert engine_resumed.scaler is not None
        # Verify state dict contents match
        assert engine_resumed.scaler.state_dict() == loaded.scaler_state_dict


def test_backward_compatibility_v1_0_checkpoint_without_scaler_state() -> None:
    """Schema v1.0 checkpoints without scaler_state_dict load without error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        cfg = TrainingConfig(hidden_dim=16, num_layers=2)

        # Construct legacy v1.0 checkpoint dict without scaler_state_dict
        legacy_data: dict[str, Any] = {
            "schema_version": "1.0",
            "model_architecture": "graphsage",
            "model_state_dict": {},
            "scoring_head_state_dict": {},
            "optimizer_state_dict": {},
            "scheduler_state_dict": None,
            "epoch": 2,
            "global_step": 20,
            "best_metric_value": 0.5,
            "best_metric_name": "recall_at_100",
            "config": cfg.to_dict(),
            "rng_states": {},
            "standardizer_provenance": None,
            "dataset_split_identity": "D4_TRAIN",
        }
        legacy_path = Path(tmpdir) / "legacy_v1_0.pt"
        torch.save(legacy_data, legacy_path)

        # CheckpointManager loads v1.0 cleanly
        loaded = mgr.load(legacy_path)
        assert loaded.schema_version == "1.0"
        assert loaded.scaler_state_dict is None
        assert loaded.epoch == 2


def test_resume_with_gradient_accumulation_and_partial_window() -> None:
    """Resume behaves correctly with gradient accumulation and partial window flushes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 5 batches per epoch with accum_steps=3 -> 1 full window of 3 + 1 partial window of 2
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=1,
            batch_size=1,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)
        batches = [_make_dummy_batch(float(i * 10)) for i in range(1, 6)]

        res = engine.fit(train_batch_generator_fn=lambda ep: batches)
        assert res.total_epochs_trained == 1
        # In epoch 1: 5 batches with accum_steps=3 triggers 2 optimizer steps (1 full + 1 partial)
        assert engine.opt_manager.total_optimizer_steps == 2
        assert engine.opt_manager.current_accum_count == 0

        # Resume for epoch 2
        cfg_resume = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            batch_size=1,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(res.latest_checkpoint_path),
        )
        engine_resumed = GNNTrainingEngine(cfg_resume)
        assert engine_resumed.current_epoch == 1
        assert engine_resumed.opt_manager.current_accum_count == 0

        res_resumed = engine_resumed.fit(train_batch_generator_fn=lambda ep: batches)
        assert res_resumed.total_epochs_trained == 2
        assert engine_resumed.opt_manager.total_optimizer_steps == 4
        assert engine_resumed.opt_manager.current_accum_count == 0


def test_validation_and_checkpoint_selection_restricted_to_d4_validation() -> None:
    """Validation evaluator enforces D4 boundaries [691200, 1036800)s strictly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            eval_every_epochs=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)

        train_batch = _make_dummy_batch(10.0)

        # 1. Valid validation batch inside [691200, 1036800)
        valid_val_time = float(VAL_START_TIME) + 100.0
        val_batch_valid = _make_dummy_batch(valid_val_time)

        res = engine.fit(
            train_batch_generator_fn=lambda ep: [train_batch],
            val_batch_generator_fn=lambda: [val_batch_valid],
        )
        assert res.total_epochs_trained == 2
        assert (Path(tmpdir) / "ckpts" / "checkpoint_best.pt").exists()

        # 2. Validation batch outside D4 validation window (e.g. Day 0 t=100.0) triggers ValueError
        val_batch_invalid_day0 = _make_dummy_batch(100.0)
        with pytest.raises(ValueError, match="Validation time boundary violation"):
            engine.validate(epoch=1, val_batches=[val_batch_invalid_day0])

        # 3. Validation batch in D4 test partition (t >= 1036800) triggers ValueError
        val_batch_invalid_test = _make_dummy_batch(float(VAL_END_TIME) + 10.0)
        with pytest.raises(ValueError, match="Validation time boundary violation"):
            engine.validate(epoch=1, val_batches=[val_batch_invalid_test])
