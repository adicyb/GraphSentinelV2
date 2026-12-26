"""Phase 6.3.3 operational safety, atomic checkpointing, NVMe spill, and gated resume tests."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
from torch_geometric.data import HeteroData

from graphsentinel.evaluation.streaming_eval import (
    StreamingPartitionEvaluator,
    validate_spill_directory,
)
from graphsentinel.graph.sampler import CausalNeighborSubgraph
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
    GNNCheckpoint,
    atomic_torch_save,
)
from graphsentinel.training.collator import TemporalTrainingBatch
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.reproducibility import capture_rng_state, set_seed


def _make_dummy_batch(query_time: float = 100.0) -> TemporalTrainingBatch:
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


def _make_ckpt(epoch: int, global_step: int, best_val: float) -> GNNCheckpoint:
    model = HeteroGraphSAGE(hidden_dim=16, num_layers=2)
    head = TripartiteEventScoringHead(hidden_dim=16)
    cfg = TrainingConfig(hidden_dim=16, num_layers=2, checkpoint_dir="tmp_ck", log_dir="tmp_lg")
    return GNNCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_architecture="graphsage",
        model_state_dict=model.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={"step": global_step},
        scheduler_state_dict=None,
        epoch=epoch,
        global_step=global_step,
        best_metric_value=best_val,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states=capture_rng_state(),
        standardizer_provenance={"fitted": True},
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_atomic_checkpoint_latest_and_best_consistent() -> None:
    """CheckpointManager.save writes consistent latest & best checkpoints with equal payloads."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        ckpt = _make_ckpt(epoch=1, global_step=100, best_val=0.42)
        latest_path = mgr.save(ckpt, filename="checkpoint_latest.pt", is_best=True)
        best_path = Path(tmpdir) / "checkpoint_best.pt"
        assert latest_path.exists()
        assert best_path.exists()
        assert _sha256(latest_path) == _sha256(best_path)
        assert not [p for p in Path(tmpdir).iterdir() if p.name.endswith(".tmp")]


def test_atomic_checkpoint_preserves_previous_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed write never corrupts existing latest/best checkpoints or leaves .tmp files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        ckpt1 = _make_ckpt(epoch=1, global_step=100, best_val=0.42)
        latest_path = mgr.save(ckpt1, filename="checkpoint_latest.pt", is_best=True)
        best_path = Path(tmpdir) / "checkpoint_best.pt"
        orig_latest_sha = _sha256(latest_path)
        orig_best_sha = _sha256(best_path)

        ckpt2 = _make_ckpt(epoch=2, global_step=200, best_val=0.77)

        # Case A: Fail immediately during checkpoint_latest serialization
        real_save = torch.save

        def _fail_first_save(*args: Any, **kwargs: Any) -> None:
            raise OSError("Simulated write interruption during checkpoint save")

        monkeypatch.setattr(torch, "save", _fail_first_save)
        with pytest.raises(OSError, match="Simulated write interruption"):
            mgr.save(ckpt2, filename="checkpoint_latest.pt", is_best=True)

        assert _sha256(latest_path) == orig_latest_sha
        assert _sha256(best_path) == orig_best_sha
        assert [p.name for p in Path(tmpdir).iterdir() if ".tmp" in p.name] == []

        # Case B: checkpoint_latest succeeds, checkpoint_best fails mid-write -> best intact
        call_count = 0

        def _fail_second_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise RuntimeError("Simulated interruption writing checkpoint_best.pt")
            real_save(obj, f, *args, **kwargs)

        monkeypatch.setattr(torch, "save", _fail_second_save)
        with pytest.raises(RuntimeError, match="checkpoint_best.pt"):
            mgr.save(ckpt2, filename="checkpoint_latest.pt", is_best=True)

        monkeypatch.setattr(torch, "save", real_save)
        # latest was updated cleanly to ep2, while prior best remains completely uncorrupted!
        assert mgr.load(latest_path).epoch == 2
        assert mgr.load(best_path).epoch == 1
        assert _sha256(best_path) == orig_best_sha
        assert [p.name for p in Path(tmpdir).iterdir() if ".tmp" in p.name] == []


def test_atomic_torch_save_failure_leaves_existing_target_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """atomic_torch_save cleans up temporary files and keeps target untouched on errors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "state.pt"
        atomic_torch_save({"epoch": 1}, target)
        orig_sha = _sha256(target)

        def _broken_save(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("Simulated disk full")

        monkeypatch.setattr(torch, "save", _broken_save)
        with pytest.raises(OSError, match="Simulated disk full"):
            atomic_torch_save({"epoch": 2}, target)

        assert _sha256(target) == orig_sha
        assert [p.name for p in Path(tmpdir).iterdir() if p.name != "state.pt"] == []


def test_validate_spill_directory_rejects_tmpfs_and_insufficient_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_spill_directory blocks RAM-backed tmpfs for full-D4 and insufficient space."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir) / "spill_dir"
        # Allow when reject_tmpfs=False and space threshold is small
        resolved = validate_spill_directory(base, min_free_bytes=1024, reject_tmpfs=False)
        assert resolved.exists()
        assert list(resolved.iterdir()) == []

        # Reject when mount fstype reports tmpfs
        monkeypatch.setattr(
            "graphsentinel.evaluation.streaming_eval.detect_filesystem_type",
            lambda _p: "tmpfs",
        )
        with pytest.raises(ValueError, match="RAM-backed"):
            validate_spill_directory(base, min_free_bytes=1024, reject_tmpfs=True)

        # Accept non-tmpfs persistent fstype like ext4, but reject absurd space demand
        monkeypatch.setattr(
            "graphsentinel.evaluation.streaming_eval.detect_filesystem_type",
            lambda _p: "ext4",
        )
        validated = validate_spill_directory(base, min_free_bytes=1024, reject_tmpfs=True)
        assert validated == base.resolve()

        with pytest.raises(OSError, match="Insufficient free space"):
            validate_spill_directory(base, min_free_bytes=10**18, reject_tmpfs=True)


def test_streaming_evaluator_custom_temp_dir_cleanup_success_and_interrupt() -> None:
    """StreamingPartitionEvaluator isolates spill files in temp_dir and cleans up always."""
    with tempfile.TemporaryDirectory() as tmpdir:
        custom_spill = Path(tmpdir) / "nvme_spill"

        # 1. Success path (including external merge spill with max_direct_positives=1)
        pos_keys = {(691201, "U1", "C1", "C2"), (691202, "U2", "C1", "C3")}
        ev = StreamingPartitionEvaluator(
            split=SplitPartition.VAL,
            model_name="HeteroGraphSAGE",
            ground_truth_keys=pos_keys,
            budgets_per_day=(50,),
            authoritative_partition_positives=266,
            temp_dir=custom_spill,
            spill_chunk_size=5,
            max_direct_positives=1,
        )
        for i in range(15):
            u = "U1" if i == 0 else ("U2" if i == 1 else f"UX{i}")
            c2 = "C2" if i == 0 else ("C3" if i == 1 else f"CX{i}")
            t = 691201 + (0 if i == 0 else (1 if i == 1 else i))
            ev.add_scored_record(t, u, "C1", c2, score=float(20 - i))

        # Verify spill chunk was created inside a dedicated subdir under custom_spill
        assert any(custom_spill.iterdir())
        report = ev.finalize()
        assert report.total_candidate_events == 15
        # Cleanup removes all chunk files and isolated subdir
        assert list(custom_spill.iterdir()) == []

        # 2. Interrupted evaluation path via context manager
        with pytest.raises(RuntimeError, match="Simulated interruption"):
            with StreamingPartitionEvaluator(
                split=SplitPartition.VAL,
                model_name="HeteroGraphSAGE",
                ground_truth_keys=pos_keys,
                temp_dir=custom_spill,
                spill_chunk_size=4,
            ) as interrupted_ev:
                for i in range(10):
                    interrupted_ev.add_scored_record(691210 + i, f"U{i}", "C1", "C2", score=1.0)
                assert any(custom_spill.iterdir())
                raise RuntimeError("Simulated interruption")

        assert list(custom_spill.iterdir()) == []


def test_stop_after_epoch_one_gate_resumes_identically_to_uninterrupted() -> None:
    """Stopping cleanly after Epoch 1 keeps multi-epoch horizon for identical Stage-2 resume."""
    device = "cpu"
    batches = [_make_dummy_batch(10.0), _make_dummy_batch(20.0), _make_dummy_batch(30.0)]

    # Run 1: Uninterrupted 3 epochs with fixed total_steps
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp1:
        cfg1 = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=2,
            num_epochs=3,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp1}/ckpts",
            log_dir=f"{tmp1}/logs",
        )
        eng1 = GNNTrainingEngine(cfg1, total_steps=6)
        res1 = eng1.fit(train_batch_generator_fn=lambda _ep: batches)
        assert res1.total_epochs_trained == 3
        lr_uninterrupted = eng1.opt_manager.current_lr
        steps_uninterrupted = eng1.opt_manager.total_optimizer_steps
        params_uninterrupted = [p.detach().clone() for p in eng1.model.parameters()]

    # Run 2: Gated Epoch 1 (`stop_after_epoch=1`), then resume to Epoch 3
    set_seed(42, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp2:
        cfg2a = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=2,
            num_epochs=3,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
        )
        eng2a = GNNTrainingEngine(cfg2a, total_steps=6)
        res2a = eng2a.fit(
            train_batch_generator_fn=lambda _ep: batches,
            stop_after_epoch=1,
        )
        assert res2a.total_epochs_trained == 1
        assert res2a.stopped_early is False
        assert eng2a.config.num_epochs == 3
        assert eng2a.opt_manager.current_lr > cfg2a.min_lr
        ckpt_latest = Path(tmp2) / "ckpts" / "checkpoint_latest.pt"
        assert ckpt_latest.exists()

        cfg2b = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=2,
            num_epochs=3,
            device=device,
            seed=42,
            checkpoint_dir=f"{tmp2}/ckpts",
            log_dir=f"{tmp2}/logs",
            resume_checkpoint_path=str(ckpt_latest),
        )
        eng2b = GNNTrainingEngine(cfg2b, total_steps=6)
        res2b = eng2b.fit(train_batch_generator_fn=lambda _ep: batches)
        assert res2b.total_epochs_trained == 3
        assert eng2b.opt_manager.total_optimizer_steps == steps_uninterrupted
        assert abs(eng2b.opt_manager.current_lr - lr_uninterrupted) <= 1e-12
        for p_u, p_r in zip(params_uninterrupted, eng2b.model.parameters(), strict=True):
            assert torch.allclose(p_u, p_r, atol=1e-7)


def test_cli_rejects_explicit_tmpfs_eval_temp_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing explicit --eval-temp-dir on RAM-backed tmpfs fails fast before training."""
    import subprocess
    import sys

    from graphsentinel.evaluation.streaming_eval import detect_filesystem_type

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_probe = Path(tmpdir) / "tmpfs_probe"
        if detect_filesystem_type(Path(tmpdir)) != "tmpfs":
            pytest.skip("Host /tmp is not mounted as tmpfs")

        cmd = [
            sys.executable,
            "scripts/train_gnn.py",
            "--config",
            "configs/graphsage_train.yaml",
            "--eval-temp-dir",
            str(tmp_probe),
            "--output-dir",
            tmpdir,
            "--run-id",
            "tmpfs_reject_test",
            "--stop-after-epoch",
            "1",
            "--max-train-events",
            "10",
            "--max-val-events",
            "10",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode != 0
        assert "RAM-backed" in res.stderr

