"""Regression tests for Phase 4.4.2 accumulation flush, early stopping, and schema v1.2."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Iterator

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
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.reproducibility import capture_rng_state, set_seed
from graphsentinel.training.validator import ValidationResult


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


def test_streaming_generator_not_divisible_by_accum_steps() -> None:
    """Streaming generator with batch count not divisible by accum_steps flushes at epoch end."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 5 batches with accum_steps=3 -> 1 full window of 3 + 1 trailing window of 2
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)

        def stream_gen() -> Iterator[TemporalTrainingBatch]:
            for i in range(1, 6):
                yield _make_dummy_batch(float(i * 10))

        # Pass pure generator (not a list)
        loss = engine.train_epoch(epoch=1, batch_source=stream_gen())
        assert loss > 0.0

        # Verify that trailing 2 batches were stepped during epoch completion
        assert engine.opt_manager.total_optimizer_steps == 2
        assert engine.opt_manager.current_accum_count == 0

        # Verify parameter gradients are zeroed
        for p in engine.model.parameters():
            assert p.grad is None
        for p in engine.scoring_head.parameters():
            assert p.grad is None


def test_streaming_generator_divisible_by_accum_steps() -> None:
    """Streaming generator divisible by accum_steps steps normally without duplicate step."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 6 batches with accum_steps=3 -> exactly 2 full windows
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)

        def stream_gen() -> Iterator[TemporalTrainingBatch]:
            for i in range(1, 7):
                yield _make_dummy_batch(float(i * 10))

        loss = engine.train_epoch(epoch=1, batch_source=stream_gen())
        assert loss > 0.0

        # Exactly 2 optimizer steps, no duplicate step on flush
        assert engine.opt_manager.total_optimizer_steps == 2
        assert engine.opt_manager.current_accum_count == 0


def test_no_double_optimizer_step_after_final_batch_flushing() -> None:
    """List-based and generator batches execute identical steps without double stepping."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )

        # 1. List-based source with 5 batches
        engine_list = GNNTrainingEngine(cfg)
        batches_list = [_make_dummy_batch(float(i * 10)) for i in range(1, 6)]
        engine_list.train_epoch(epoch=1, batch_source=batches_list)
        assert engine_list.opt_manager.total_optimizer_steps == 2
        assert engine_list.opt_manager.current_accum_count == 0

        # Manual second call to _flush_accumulation should be no-op
        did_step = engine_list._flush_accumulation()
        assert did_step is False
        assert engine_list.opt_manager.total_optimizer_steps == 2

        # 2. Generator-based source with 5 batches
        engine_gen = GNNTrainingEngine(cfg)
        engine_gen.train_epoch(
            epoch=1,
            batch_source=(b for b in [_make_dummy_batch(float(i * 10)) for i in range(1, 6)]),
        )
        assert engine_gen.opt_manager.total_optimizer_steps == 2
        assert engine_gen.opt_manager.current_accum_count == 0

        # Manual second call to _flush_accumulation should be no-op
        did_step_gen = engine_gen._flush_accumulation()
        assert did_step_gen is False
        assert engine_gen.opt_manager.total_optimizer_steps == 2


def test_correct_partial_window_gradient_scaling() -> None:
    """Partial window gradients are rescaled by (accum_steps / current_accum_count)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Run A: 1 batch with accum_steps=1 (unscaled baseline)
        set_seed(42, deterministic=True)
        cfg_a = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=1,
            learning_rate=0.01,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts_a",
            log_dir=f"{tmpdir}/logs_a",
        )
        engine_a = GNNTrainingEngine(cfg_a)
        batch = _make_dummy_batch(10.0)
        engine_a.train_batch(batch, is_final_in_epoch=False)
        params_a = [p.detach().clone() for p in engine_a.model.parameters()]

        # Run B: 1 batch with accum_steps=4 (loss/4, then flush rescales by 4/1 = 4.0)
        set_seed(42, deterministic=True)
        cfg_b = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=4,
            learning_rate=0.01,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts_b",
            log_dir=f"{tmpdir}/logs_b",
        )
        engine_b = GNNTrainingEngine(cfg_b)
        engine_b.train_batch(batch, is_final_in_epoch=False)
        assert engine_b.opt_manager.current_accum_count == 1
        assert engine_b.opt_manager.total_optimizer_steps == 0

        # Flush trailing window
        flushed = engine_b._flush_accumulation()
        assert flushed is True
        assert engine_b.opt_manager.total_optimizer_steps == 1
        assert engine_b.opt_manager.current_accum_count == 0
        params_b = [p.detach().clone() for p in engine_b.model.parameters()]

        # Both runs must produce mathematically identical parameters
        for p_a, p_b in zip(params_a, params_b, strict=True):
            assert torch.allclose(p_a, p_b, atol=1e-6), (
                f"Mismatch in partial scaling: max diff {(p_a - p_b).abs().max().item():.6e}"
            )


def test_accumulation_state_after_epoch_completion_and_empty_epoch() -> None:
    """Accumulation count is 0 and grads are None after train_epoch, including empty epochs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)

        # Empty epoch
        loss = engine.train_epoch(epoch=1, batch_source=[])
        assert loss == 0.0
        assert engine.opt_manager.current_accum_count == 0
        assert engine.opt_manager.total_optimizer_steps == 0
        for p in engine.model.parameters():
            assert p.grad is None

        # Empty generator
        def empty_gen() -> Iterator[TemporalTrainingBatch]:
            if False:
                yield _make_dummy_batch()

        loss_gen = engine.train_epoch(epoch=2, batch_source=empty_gen())
        assert loss_gen == 0.0
        assert engine.opt_manager.current_accum_count == 0
        assert engine.opt_manager.total_optimizer_steps == 0


def test_early_stopping_patience_counter_preserved_across_resume() -> None:
    """Patience counter is saved in checkpoint and restored upon resumption."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=3,
            patience=5,
            primary_metric="val_loss",
            metric_mode="min",
            eval_every_epochs=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
        )
        engine = GNNTrainingEngine(cfg)
        batch = _make_dummy_batch(10.0)

        # Val losses: epoch 1: 0.5 (best), epoch 2: 0.8 (worse), epoch 3: 1.0 (worse)
        val_losses = [0.5, 0.8, 1.0]

        def mock_val(epoch: int) -> ValidationResult:
            return ValidationResult(
                epoch=epoch,
                val_loss=val_losses[epoch - 1],
            )

        # Fit 3 epochs with mock validation
        engine.validate = (  # type: ignore[method-assign]
            lambda epoch, val_batches=None, val_ground_truth_keys=None: mock_val(epoch)
        )
        res = engine.fit(
            train_batch_generator_fn=lambda ep: [batch],
            val_batch_generator_fn=lambda: [batch],
        )

        assert res.total_epochs_trained == 3
        assert engine.best_epoch == 1
        assert engine.best_metric_value == 0.5
        assert engine.patience_counter == 2  # Epoch 2 (worse -> 1), Epoch 3 (worse -> 2)

        # Verify saved checkpoint contains patience_counter and best_epoch
        latest_ckpt = engine.checkpoints.load(res.latest_checkpoint_path)
        assert latest_ckpt.schema_version == CHECKPOINT_SCHEMA_VERSION
        assert latest_ckpt.best_epoch == 1
        assert latest_ckpt.patience_counter == 2

        # Resume engine and verify restored patience_counter
        cfg_resume = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=5,
            patience=5,
            primary_metric="val_loss",
            metric_mode="min",
            eval_every_epochs=1,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(res.latest_checkpoint_path),
        )
        engine_resumed = GNNTrainingEngine(cfg_resume)
        assert engine_resumed.best_epoch == 1
        assert engine_resumed.patience_counter == 2
        assert engine_resumed.current_epoch == 3


def test_best_epoch_preserved_across_resume() -> None:
    """Best epoch is accurately tracked and not overwritten with latest epoch on resume."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        cfg = TrainingConfig(model_type="graphsage", hidden_dim=16, num_layers=2)

        model = HeteroGraphSAGE(hidden_dim=16, num_layers=2)
        head = TripartiteEventScoringHead(hidden_dim=16)

        # Checkpoint saved at epoch 5, but best epoch was epoch 2 with metric 0.95
        ckpt = GNNCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            model_architecture="graphsage",
            model_state_dict=model.state_dict(),
            scoring_head_state_dict=head.state_dict(),
            optimizer_state_dict={},
            scheduler_state_dict=None,
            epoch=5,
            global_step=50,
            best_metric_value=0.95,
            best_metric_name="recall_at_100",
            config=cfg.to_dict(),
            rng_states=capture_rng_state(),
            standardizer_provenance=None,
            best_epoch=2,
            patience_counter=3,
        )
        path = mgr.save(ckpt, filename="ckpt_latest.pt")

        cfg_res = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/logs",
            resume_checkpoint_path=str(path),
        )
        engine_res = GNNTrainingEngine(cfg_res)
        assert engine_res.current_epoch == 5
        assert engine_res.best_epoch == 2  # NOT 5!
        assert engine_res.best_metric_value == 0.95
        assert engine_res.patience_counter == 3


def test_uninterrupted_vs_resumed_equivalence_with_early_stopping() -> None:
    """Uninterrupted and resumed runs trigger early stopping identically with equal weights."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Progression: Ep 1: 1.0 (best), Ep 2: 1.2 (patience 1), Ep 3: 1.3 (patience 2 >= 2 -> stop)
    val_losses = [1.0, 1.2, 1.3, 1.4, 1.5]

    def mock_val(ep: int) -> ValidationResult:
        return ValidationResult(
            epoch=ep,
            val_loss=val_losses[ep - 1],
        )

    # 1. Uninterrupted Run: num_epochs=5, patience=2 -> early stops at epoch 3
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp1:
        cfg1 = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=5,
            patience=2,
            primary_metric="val_loss",
            metric_mode="min",
            eval_every_epochs=1,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp1}/ckpts",
            log_dir=f"{tmp1}/logs",
        )
        engine1 = GNNTrainingEngine(cfg1)
        engine1.validate = (  # type: ignore[method-assign]
            lambda epoch, val_batches=None, val_ground_truth_keys=None: mock_val(epoch)
        )
        batch1 = _make_dummy_batch(10.0)

        res1 = engine1.fit(
            train_batch_generator_fn=lambda ep: [batch1],
            val_batch_generator_fn=lambda: [batch1],
        )

        assert res1.total_epochs_trained == 3
        assert res1.best_epoch == 1
        assert res1.stopped_early is True
        params_unint_model = [p.detach().clone() for p in engine1.model.parameters()]
        params_unint_head = [p.detach().clone() for p in engine1.scoring_head.parameters()]

    # 2. Interrupted Run: trains 2 epochs, checkpoints, resumes to complete 5 epochs with patience=2
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp2:
        cfg2_a = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            patience=2,
            primary_metric="val_loss",
            metric_mode="min",
            eval_every_epochs=1,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
        )
        engine2_a = GNNTrainingEngine(cfg2_a)
        engine2_a.validate = (  # type: ignore[method-assign]
            lambda epoch, val_batches=None, val_ground_truth_keys=None: mock_val(epoch)
        )
        batch2 = _make_dummy_batch(10.0)

        res2_a = engine2_a.fit(
            train_batch_generator_fn=lambda ep: [batch2],
            val_batch_generator_fn=lambda: [batch2],
        )
        assert res2_a.total_epochs_trained == 2
        assert res2_a.stopped_early is False
        assert engine2_a.patience_counter == 1
        assert engine2_a.best_epoch == 1

        # Resume engine for remaining epochs
        cfg2_b = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=5,
            patience=2,
            primary_metric="val_loss",
            metric_mode="min",
            eval_every_epochs=1,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
            resume_checkpoint_path=str(res2_a.latest_checkpoint_path),
        )
        engine2_b = GNNTrainingEngine(cfg2_b)
        assert engine2_b.current_epoch == 2
        assert engine2_b.best_epoch == 1
        assert engine2_b.patience_counter == 1

        engine2_b.validate = (  # type: ignore[method-assign]
            lambda epoch, val_batches=None, val_ground_truth_keys=None: mock_val(epoch)
        )
        res2_b = engine2_b.fit(
            train_batch_generator_fn=lambda ep: [batch2],
            val_batch_generator_fn=lambda: [batch2],
        )

        # Resumed run must early stop at exactly epoch 3
        assert res2_b.total_epochs_trained == 3
        assert res2_b.best_epoch == 1
        assert res2_b.stopped_early is True
        params_res_model = [p.detach().clone() for p in engine2_b.model.parameters()]
        params_res_head = [p.detach().clone() for p in engine2_b.scoring_head.parameters()]

    # Assert exact parameter equivalence across both model and scoring head
    for p_unint, p_res in zip(params_unint_model, params_res_model, strict=True):
        assert torch.allclose(p_unint, p_res, atol=1e-5), (
            f"Model param mismatch: max diff {(p_unint - p_res).abs().max().item():.6e}"
        )
    for p_unint, p_res in zip(params_unint_head, params_res_head, strict=True):
        assert torch.allclose(p_unint, p_res, atol=1e-5), (
            f"Head param mismatch: max diff {(p_unint - p_res).abs().max().item():.6e}"
        )


def test_backward_compatibility_schema_v1_0_and_v1_1() -> None:
    """Schema v1.0 and v1.1 checkpoints load cleanly into v1.2 engine and execute subsequent fit."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        cfg = TrainingConfig(model_type="graphsage", hidden_dim=16, num_layers=2)
        model = HeteroGraphSAGE(hidden_dim=16, num_layers=2)
        head = TripartiteEventScoringHead(hidden_dim=16)

        # 1. Schema v1.0 checkpoint (no scaler_state_dict, no best_epoch, no patience_counter)
        v1_0_data: dict[str, Any] = {
            "schema_version": "1.0",
            "model_architecture": "graphsage",
            "model_state_dict": model.state_dict(),
            "scoring_head_state_dict": head.state_dict(),
            "optimizer_state_dict": {},
            "scheduler_state_dict": None,
            "epoch": 2,
            "global_step": 20,
            "best_metric_value": 0.45,
            "best_metric_name": "recall_at_100",
            "config": cfg.to_dict(),
            "rng_states": capture_rng_state(),
            "standardizer_provenance": None,
            "dataset_split_identity": "D4_TRAIN",
        }
        path_v1_0 = Path(tmpdir) / "ckpt_v1_0.pt"
        torch.save(v1_0_data, path_v1_0)

        ckpt_v1_0 = mgr.load(path_v1_0)
        assert ckpt_v1_0.schema_version == "1.0"
        assert ckpt_v1_0.scaler_state_dict is None
        assert ckpt_v1_0.best_epoch == 2
        assert ckpt_v1_0.patience_counter == 0

        # Verify engine resumes from v1.0
        cfg_res_v1_0 = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=3,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts_v1_0",
            log_dir=f"{tmpdir}/logs_v1_0",
            resume_checkpoint_path=str(path_v1_0),
        )
        engine_v1_0 = GNNTrainingEngine(cfg_res_v1_0)
        assert engine_v1_0.current_epoch == 2
        assert engine_v1_0.best_epoch == 2
        assert engine_v1_0.patience_counter == 0
        res_v1_0 = engine_v1_0.fit(train_batch_generator_fn=lambda ep: [_make_dummy_batch()])
        assert res_v1_0.total_epochs_trained == 3

        # 2. Schema v1.1 checkpoint (has scaler_state_dict, no best_epoch, no patience_counter)
        v1_1_data: dict[str, Any] = {
            "schema_version": "1.1",
            "model_architecture": "graphsage",
            "model_state_dict": model.state_dict(),
            "scoring_head_state_dict": head.state_dict(),
            "optimizer_state_dict": {},
            "scheduler_state_dict": None,
            "epoch": 1,
            "global_step": 10,
            "best_metric_value": 0.60,
            "best_metric_name": "recall_at_100",
            "config": cfg.to_dict(),
            "rng_states": capture_rng_state(),
            "standardizer_provenance": None,
            "dataset_split_identity": "D4_TRAIN",
            "scaler_state_dict": {"scale": 32768.0},
        }
        path_v1_1 = Path(tmpdir) / "ckpt_v1_1.pt"
        torch.save(v1_1_data, path_v1_1)

        ckpt_v1_1 = mgr.load(path_v1_1)
        assert ckpt_v1_1.schema_version == "1.1"
        assert ckpt_v1_1.scaler_state_dict == {"scale": 32768.0}
        assert ckpt_v1_1.best_epoch == 1
        assert ckpt_v1_1.patience_counter == 0

        # Verify engine resumes from v1.1
        cfg_res_v1_1 = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            device="cpu",
            checkpoint_dir=f"{tmpdir}/ckpts_v1_1",
            log_dir=f"{tmpdir}/logs_v1_1",
            resume_checkpoint_path=str(path_v1_1),
        )
        engine_v1_1 = GNNTrainingEngine(cfg_res_v1_1)
        assert engine_v1_1.current_epoch == 1
        assert engine_v1_1.best_epoch == 1
        assert engine_v1_1.patience_counter == 0
        res_v1_1 = engine_v1_1.fit(train_batch_generator_fn=lambda ep: [_make_dummy_batch()])
        assert res_v1_1.total_epochs_trained == 2
