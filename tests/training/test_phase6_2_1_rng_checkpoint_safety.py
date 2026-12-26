"""Phase 6.2.1 regression tests for checkpoint v1.4 RNG safety and chunk seed determinism."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from graphsentinel.graph.negative_sampler import NegativeSampler
from graphsentinel.graph.rng_state import (
    RNG_STATE_SCHEMA_VERSION,
    derive_deterministic_chunk_seed,
    validate_torch_generator_tensor_state,
)
from graphsentinel.graph.sampler import (
    HeteroNeighborSampler,
    sample_subbatches_with_midpoint_split,
)
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
)
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.reproducibility import set_seed
from graphsentinel.training.validator import ValidationResult
from graphsentinel.utils.chronological import VAL_START_TIME


def _ev(t: int, u: str, s: str, d: str) -> AuthEvent:
    return AuthEvent(
        time=t,
        src_user=u,
        dst_user=u,
        src_computer=s,
        dst_computer=d,
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
    )


def _build_dense_history_events() -> list[AuthEvent]:
    """Build causal warmup history t in {10, 20} plus a multi-chunk timestamp t=30."""
    events: list[AuthEvent] = []
    # High degree > fanout ([4, 3]) at warmup timestamps so neighbor RNG affects topology
    for t in (10, 20):
        for u_idx in range(4):
            for h_idx in range(10):
                events.append(
                    _ev(
                        t,
                        f"U{u_idx}",
                        f"H{(u_idx + h_idx) % 10}",
                        f"H{(u_idx + h_idx + 1) % 10}",
                    )
                )
    # Timestamp 30 has 12 events -> 3 chunks of batch_size=4 at the exact same timestamp
    for idx in range(12):
        events.append(
            _ev(
                30,
                f"U{idx % 4}",
                f"H{idx % 10}",
                f"H{(idx + 3) % 10}",
            )
        )
    return events


def test_checkpoint_load_and_resume_all_schema_versions(tmp_path: Path) -> None:
    """Valid checkpoints from v1.0, v1.1, v1.2, v1.3, and v1.4 load and resume cleanly."""
    assert CHECKPOINT_SCHEMA_VERSION == "1.4"

    events = _build_dense_history_events()
    pipe_cfg = PipelineConfig(
        batch_size=4,
        fanout=[4, 3],
        num_negatives=1,
        seed=42,
        min_time=0,
        max_time=100,
        compact_tracker=True,
        e_subbatch_target=90_000,
    )

    set_seed(42, deterministic=True)
    pipe = TemporalTrainingDataPipeline(pipe_cfg)
    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=1,
        batch_size=4,
        total_optimizer_steps=20,
        patience=3,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / "base_ckpts"),
        log_dir=str(tmp_path / "base_logs"),
    )
    engine = GNNTrainingEngine(
        cfg,
        total_steps=20,
        neg_sampler=pipe.neg_generator,
        neighbor_sampler=pipe.sampler,
    )
    engine.fit(
        train_batch_generator_fn=lambda ep: (
            pipe.reset_epoch_tracker(),
            list(pipe.stream_batches(events)),
        )[1]
    )
    base_ckpt = engine.create_checkpoint(
        epoch=1,
        best_metric_val=0.42,
        best_metric_name="val_loss",
        best_epoch=1,
        patience_counter=1,
    )
    assert base_ckpt.schema_version == "1.4"
    assert isinstance(base_ckpt.neg_sampler_rng_state, dict)
    assert isinstance(base_ckpt.neighbor_sampler_rng_state, dict)
    assert base_ckpt.neg_sampler_rng_state["schema_version"] == RNG_STATE_SCHEMA_VERSION
    assert base_ckpt.neighbor_sampler_rng_state["backend"] == "torch_legacy"
    assert base_ckpt.neighbor_sampler_rng_state["rng_algorithm"] == "torch_generator"

    mgr = CheckpointManager(tmp_path / "compat_ckpts")
    for ver in ("1.0", "1.1", "1.2", "1.3", "1.4"):
        payload = asdict(base_ckpt)
        payload["schema_version"] = ver
        if ver == "1.0":
            payload.pop("scaler_state_dict", None)
            payload.pop("best_epoch", None)
            payload.pop("patience_counter", None)
            payload.pop("neg_sampler_rng_state", None)
            payload.pop("neighbor_sampler_rng_state", None)
        elif ver == "1.1":
            payload["scaler_state_dict"] = {"scale": 1024.0}
            payload.pop("best_epoch", None)
            payload.pop("patience_counter", None)
            payload.pop("neg_sampler_rng_state", None)
            payload.pop("neighbor_sampler_rng_state", None)
        elif ver == "1.2":
            payload.pop("neg_sampler_rng_state", None)
            payload.pop("neighbor_sampler_rng_state", None)
        elif ver == "1.3":
            payload["neg_sampler_rng_state"] = (
                pipe.neg_generator.sampler.get_rng_state()["state"].clone()
            )
            payload["neighbor_sampler_rng_state"] = pipe.sampler.get_rng_state()["state"].clone()

        ckpt_file = tmp_path / f"ckpt_v{ver}.pt"
        torch.save(payload, ckpt_file)

        loaded = mgr.load(ckpt_file)
        assert loaded.schema_version == ver

        resumed_pipe = TemporalTrainingDataPipeline(pipe_cfg)
        resumed_cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            num_epochs=2,
            batch_size=4,
            total_optimizer_steps=20,
            patience=3,
            device="cpu",
            seed=42,
            checkpoint_dir=str(tmp_path / f"res_ckpts_{ver}"),
            log_dir=str(tmp_path / f"res_logs_{ver}"),
            resume_checkpoint_path=str(ckpt_file),
        )
        resumed_engine = GNNTrainingEngine(
            resumed_cfg,
            total_steps=20,
            neg_sampler=resumed_pipe.neg_generator,
            neighbor_sampler=resumed_pipe.sampler,
        )
        assert resumed_engine.current_epoch == 1
        assert resumed_engine.global_step == base_ckpt.global_step
        if ver in ("1.2", "1.3", "1.4"):
            assert resumed_engine.best_epoch == 1
            assert resumed_engine.patience_counter == 1
        if ver in ("1.3", "1.4"):
            assert torch.equal(
                resumed_pipe.sampler.get_rng_state()["state"],
                base_ckpt.neighbor_sampler_rng_state["state"],
            )
            assert torch.equal(
                resumed_pipe.neg_generator.sampler.get_rng_state()["state"],
                base_ckpt.neg_sampler_rng_state["state"],
            )

        res = resumed_engine.fit(
            train_batch_generator_fn=lambda ep, p=resumed_pipe: (
                p.reset_epoch_tracker(),
                list(p.stream_batches(events)),
            )[1]
        )
        assert res.total_epochs_trained == 2


def test_reject_malformed_v14_and_incompatible_backend_rng_states(tmp_path: Path) -> None:
    """Reject malformed v1.4 RNG payloads, incompatible backends/algorithms, and silent casts."""
    tracker = TemporalGraphTracker(compact_mode=True)
    sampler = HeteroNeighborSampler(fanout=[4, 3], seed=42)
    neg = NegativeSampler(tracker, seed=42)
    mgr = CheckpointManager(tmp_path / "bad_ckpts")
    cfg = TrainingConfig(model_type="graphsage", hidden_dim=16, num_layers=2, device="cpu")
    engine = GNNTrainingEngine(cfg, neg_sampler=neg, neighbor_sampler=sampler)
    valid_ckpt = engine.create_checkpoint(epoch=1, best_metric_val=0.5, best_metric_name="val_loss")

    # 1. Unimplemented backend on sampler initialization
    with pytest.raises(ValueError, match="not implemented"):
        HeteroNeighborSampler(rng_backend="csr_v1", rng_algorithm="pcg64")
    with pytest.raises(ValueError, match="Incompatible RNG algorithm"):
        HeteroNeighborSampler(rng_backend="torch_legacy", rng_algorithm="pcg64")

    # 2. Malformed v1.4 RNG state structures rejected on CheckpointManager.load()
    sample_state = sampler.get_rng_state()["state"]
    malformed_cases: list[Any] = [
        torch.zeros(16, dtype=torch.uint8),  # Raw tensor disallowed under v1.4
        {
            "schema_version": "1.4",
            "rng_algorithm": "torch_generator",
            "state": sample_state,
        },  # Missing backend
        {
            "schema_version": "1.4",
            "backend": "torch_legacy",
            "state": sample_state,
        },  # Missing rng_algorithm
        {
            "schema_version": "1.4",
            "backend": "torch_legacy",
            "rng_algorithm": "torch_generator",
        },  # Missing state
        {
            "schema_version": "1.3",  # Mismatched inner RNG schema_version
            "backend": "torch_legacy",
            "rng_algorithm": "torch_generator",
            "state": sampler.get_rng_state()["state"],
        },
        {
            "schema_version": "1.4",
            "backend": "torch_legacy",
            "rng_algorithm": "pcg64",  # Incompatible backend/algorithm pair
            "state": sampler.get_rng_state()["state"],
        },
        {
            "schema_version": "1.4",
            "backend": "unknown_backend",
            "rng_algorithm": "pcg64",
            "state": [1, 2, 3],
        },
        {
            "schema_version": "1.4",
            "backend": "torch_legacy",
            "rng_algorithm": "torch_generator",
            "state": torch.zeros(16, dtype=torch.float32),  # Float tensor, refuse uint8 cast
        },
    ]
    for idx, bad_rng in enumerate(malformed_cases):
        p = tmp_path / f"malformed_{idx}.pt"
        d = asdict(valid_ckpt)
        d["neighbor_sampler_rng_state"] = bad_rng
        torch.save(d, p)
        with pytest.raises((ValueError, TypeError)):
            mgr.load(p)

    # 3. Cross-backend v1.4 state (valid CSR format, wrong active backend) rejected on resume/attach
    cross_backend_payload = asdict(valid_ckpt)
    cross_backend_payload["neighbor_sampler_rng_state"] = {
        "schema_version": "1.4",
        "backend": "csr_v1",
        "rng_algorithm": "pcg64",
        "seed": 42,
        "state": {"pcg_state": 12345},
    }
    cross_path = tmp_path / "cross_backend.pt"
    torch.save(cross_backend_payload, cross_path)
    loaded_cross = mgr.load(cross_path)
    assert loaded_cross.schema_version == "1.4"

    # Immediate rejection when neighbor_sampler is passed to GNNTrainingEngine
    with pytest.raises(ValueError, match="Incompatible sampler backend"):
        GNNTrainingEngine(
            TrainingConfig(
                model_type="graphsage",
                hidden_dim=16,
                num_layers=2,
                device="cpu",
                checkpoint_dir=str(tmp_path / "cb_c"),
                log_dir=str(tmp_path / "cb_l"),
                resume_checkpoint_path=str(cross_path),
            ),
            neighbor_sampler=HeteroNeighborSampler(fanout=[4, 3], seed=42),
        )

    # Deferred rejection when sampler is attached via attach_samplers()
    deferred_engine = GNNTrainingEngine(
        TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            device="cpu",
            checkpoint_dir=str(tmp_path / "def_c"),
            log_dir=str(tmp_path / "def_l"),
            resume_checkpoint_path=str(cross_path),
        )
    )
    with pytest.raises(ValueError, match="Incompatible sampler backend"):
        deferred_engine.attach_samplers(
            neighbor_sampler=HeteroNeighborSampler(fanout=[4, 3], seed=42)
        )

    # NegativeSampler also rejects mismatched backend/algorithm and non-uint8 tensors
    with pytest.raises(ValueError, match="Incompatible sampler backend"):
        neg.set_rng_state(
            {
                "schema_version": "1.4",
                "backend": "numpy_csr",
                "rng_algorithm": "pcg64",
                "state": {"s": 1},
            }
        )
    with pytest.raises(ValueError, match="expected torch.uint8"):
        sampler.set_rng_state(torch.ones(5056, dtype=torch.int64))
    with pytest.raises(ValueError, match="expected torch.uint8"):
        neg.set_rng_state(torch.ones(5056, dtype=torch.float32))

    # Untagged legacy v1.3 raw torch.Tensor must NOT be cast into non-torch backend
    with pytest.raises(ValueError, match="silently restore untagged torch.Tensor"):
        validate_torch_generator_tensor_state(
            torch.Generator(device="cpu").get_state(),
            active_backend="csr_v1",
            active_algorithm="pcg64",
        )


def test_uninterrupted_vs_resumed_full_pipeline_v14_equivalence(tmp_path: Path) -> None:
    """Uninterrupted vs interrupted-resumed training yields exact state & trajectory equivalence."""
    events = _build_dense_history_events()
    pipe_cfg = PipelineConfig(
        batch_size=4,
        fanout=[4, 3],
        num_negatives=1,
        seed=42,
        min_time=0,
        max_time=100,
        compact_tracker=True,
        e_subbatch_target=25,  # Exercise midpoint splits during full pipeline execution
    )
    val_losses = {1: 1.0, 2: 1.2, 3: 1.3}

    # --- Run 1: Uninterrupted 3 epochs with early stopping patience=2 ---
    set_seed(42, deterministic=True)
    pipe_unint = TemporalTrainingDataPipeline(pipe_cfg)
    cfg_unint = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=5,
        batch_size=4,
        gradient_accumulation_steps=2,
        scheduler_type="cosine",
        total_optimizer_steps=20,
        patience=2,
        primary_metric="val_loss",
        metric_mode="min",
        eval_every_epochs=1,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / "unint_ckpts"),
        log_dir=str(tmp_path / "unint_logs"),
    )
    eng_unint = GNNTrainingEngine(
        cfg_unint,
        total_steps=20,
        neg_sampler=pipe_unint.neg_generator,
        neighbor_sampler=pipe_unint.sampler,
    )
    res_unint = eng_unint.fit(
        train_batch_generator_fn=lambda ep: (
            pipe_unint.reset_epoch_tracker(),
            list(pipe_unint.stream_batches(events)),
        )[1],
        streaming_val_fn=lambda ep: ValidationResult(epoch=ep, val_loss=val_losses[ep]),
    )
    assert res_unint.total_epochs_trained == 3
    assert res_unint.stopped_early is True
    assert res_unint.best_epoch == 1

    # --- Run 2: Interrupted after Epoch 2, resumed with v1.4 checkpoint to Epoch 5 ---
    set_seed(42, deterministic=True)
    pipe_part1 = TemporalTrainingDataPipeline(pipe_cfg)
    cfg_part1 = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=2,
        batch_size=4,
        gradient_accumulation_steps=2,
        scheduler_type="cosine",
        total_optimizer_steps=20,
        patience=2,
        primary_metric="val_loss",
        metric_mode="min",
        eval_every_epochs=1,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / "res_ckpts"),
        log_dir=str(tmp_path / "res_logs"),
    )
    eng_part1 = GNNTrainingEngine(
        cfg_part1,
        total_steps=20,
        neg_sampler=pipe_part1.neg_generator,
        neighbor_sampler=pipe_part1.sampler,
    )
    res_part1 = eng_part1.fit(
        train_batch_generator_fn=lambda ep: (
            pipe_part1.reset_epoch_tracker(),
            list(pipe_part1.stream_batches(events)),
        )[1],
        streaming_val_fn=lambda ep: ValidationResult(epoch=ep, val_loss=val_losses[ep]),
    )
    assert res_part1.total_epochs_trained == 2
    assert res_part1.stopped_early is False
    assert eng_part1.patience_counter == 1
    assert res_part1.latest_checkpoint_path is not None

    # Resume into fresh engine & fresh pipeline using attach_samplers pattern too
    pipe_part2 = TemporalTrainingDataPipeline(pipe_cfg)
    cfg_part2 = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=5,
        batch_size=4,
        gradient_accumulation_steps=2,
        scheduler_type="cosine",
        total_optimizer_steps=20,
        patience=2,
        primary_metric="val_loss",
        metric_mode="min",
        eval_every_epochs=1,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / "res_ckpts"),
        log_dir=str(tmp_path / "res_logs2"),
        resume_checkpoint_path=str(res_part1.latest_checkpoint_path),
    )
    eng_part2 = GNNTrainingEngine(cfg_part2, total_steps=20)
    eng_part2.attach_samplers(
        neg_sampler=pipe_part2.neg_generator,
        neighbor_sampler=pipe_part2.sampler,
    )
    res_part2 = eng_part2.fit(
        train_batch_generator_fn=lambda ep: (
            pipe_part2.reset_epoch_tracker(),
            list(pipe_part2.stream_batches(events)),
        )[1],
        streaming_val_fn=lambda ep: ValidationResult(epoch=ep, val_loss=val_losses[ep]),
    )

    assert res_part2.total_epochs_trained == res_unint.total_epochs_trained == 3
    assert res_part2.stopped_early == res_unint.stopped_early is True
    assert res_part2.best_epoch == res_unint.best_epoch == 1
    assert eng_part2.patience_counter == eng_unint.patience_counter == 2
    assert res_part2.best_metric_value == res_unint.best_metric_value
    assert res_part2.total_optimizer_steps == res_unint.total_optimizer_steps
    assert eng_part2.global_step == eng_unint.global_step
    assert abs(res_part2.final_train_loss - res_unint.final_train_loss) < 1e-7

    # Exact parameter parity
    for p1, p2 in zip(eng_unint.model.parameters(), eng_part2.model.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-7)
    for p1, p2 in zip(
        eng_unint.scoring_head.parameters(), eng_part2.scoring_head.parameters(), strict=True
    ):
        assert torch.allclose(p1, p2, atol=1e-7)

    # Optimizer, scheduler, and RNG state parity
    assert (
        eng_unint.opt_manager.scheduler.state_dict()
        == eng_part2.opt_manager.scheduler.state_dict()
    )
    assert eng_unint.opt_manager.optimizer.state_dict()["param_groups"] == (
        eng_part2.opt_manager.optimizer.state_dict()["param_groups"]
    )
    rng_u = eng_unint.create_checkpoint(3, res_unint.best_metric_value, "val_loss").rng_states
    rng_r = eng_part2.create_checkpoint(3, res_part2.best_metric_value, "val_loss").rng_states
    assert rng_u["python"] == rng_r["python"]
    assert torch.equal(rng_u["torch_cpu"], rng_r["torch_cpu"])
    assert pipe_unint.sampler.get_rng_state()["active_chunk_index"] == (
        pipe_part2.sampler.get_rng_state()["active_chunk_index"]
    )
    assert torch.equal(
        pipe_unint.neg_generator.sampler.get_rng_state()["state"],
        pipe_part2.neg_generator.sampler.get_rng_state()["state"],
    )


def test_distinct_rng_streams_for_multiple_chunks_at_same_timestamp() -> None:
    """Identical chunks at identical timestamp t must receive distinct deterministic RNG streams."""
    # Construct warmup at t=10 giving U0 20 destinations, plus alternative hosts EX_0..EX_9
    # so NegativeSampler has plenty of unobserved destinations at t=20 without exhaustion drops.
    events: list[AuthEvent] = [_ev(10, "U0", "H0", f"HD{i}") for i in range(20)]
    events.extend([_ev(10, "U1", "H0", f"HD{i}") for i in range(20)])
    events.extend([_ev(10, "U2", "HX", f"EX{i}") for i in range(20)])

    # Two IDENTICAL chunks at timestamp t=20 (4 events with batch_size=2 -> 2 chunks [0:2], [2:4]).
    # Locally both chunks have length 2 -> [lo=0, hi=2) and identical seeds (U0, H0, HD0, HD1)!
    same_t_events = [
        _ev(20, "U0", "H0", "HD0"),
        _ev(20, "U1", "H0", "HD1"),
        _ev(20, "U0", "H0", "HD0"),
        _ev(20, "U1", "H0", "HD1"),
    ]
    all_events = events + same_t_events

    cfg = PipelineConfig(
        batch_size=2,
        fanout=[4, 2],
        num_negatives=1,
        seed=42,
        min_time=0,
        max_time=100,
        compact_tracker=True,
        e_subbatch_target=90_000,
    )
    pipe_a = TemporalTrainingDataPipeline(cfg)
    pipe_b = TemporalTrainingDataPipeline(cfg)

    batches_a = list(pipe_a.stream_batches(all_events))
    batches_b = list(pipe_b.stream_batches(all_events))

    t20_a = [b for b in batches_a if int(b.query_time) == 20]
    t20_b = [b for b in batches_b if int(b.query_time) == 20]
    assert len(t20_a) == 2
    assert len(t20_b) == 2

    # Atomic same-timestamp semantics preserved: both t=20 chunks observe pre-t=20 generation
    assert t20_a[0].subgraph.committed_generation == t20_a[1].subgraph.committed_generation == 1

    # Chunks at t=20 received DISTINCT deterministic seeds & distinct sampled edge neighborhoods
    assert t20_a[0].subgraph.seed != t20_a[1].subgraph.seed
    rel = ("user", "logon_to", "host")
    assert not torch.equal(
        t20_a[0].subgraph.subgraph_data[rel].edge_index,
        t20_a[1].subgraph.subgraph_data[rel].edge_index,
    )

    # Repeated run with identical seeds produces BITWISE identical chunk streams
    for ba, bb in zip(t20_a, t20_b, strict=True):
        assert ba.subgraph.seed == bb.subgraph.seed
        for r in ALL_RELATIONS:
            assert torch.equal(
                ba.subgraph.subgraph_data[r].edge_index,
                bb.subgraph.subgraph_data[r].edge_index,
            )


def test_midpoint_split_direct_same_timestamp_chunks_remain_distinct_and_resumable() -> None:
    """Repeated calls to sample_subbatches_with_midpoint_split at same t advance chunk_idx."""
    tracker = TemporalGraphTracker(compact_mode=True)
    for i in range(25):
        tracker.stage_event(10, "U0", "H0", f"HD{i}")
    tracker.commit_timestamp_batch(10)

    def _seeds(its: list[tuple[int, int, int]]) -> dict[str, torch.Tensor]:
        h_set = sorted({x[1] for x in its} | {x[2] for x in its})
        return {
            NODE_USER: torch.tensor(sorted({x[0] for x in its}), dtype=torch.long),
            NODE_HOST: torch.tensor(h_set, dtype=torch.long),
        }

    u0 = tracker.indexer.lookup_user("U0")
    h0 = tracker.indexer.lookup_host("H0")
    hd0 = tracker.indexer.lookup_host("HD0")
    assert u0 is not None and h0 is not None and hd0 is not None
    items = [(u0, h0, hd0), (u0, h0, hd0)]

    # Uninterrupted: Chunk 0 then Chunk 1 at t=20.0
    s_unint = HeteroNeighborSampler(fanout=[4, 2], seed=77)
    out_c0_u = list(
        sample_subbatches_with_midpoint_split(
            items, s_unint, _seeds, query_time=20.0, tracker=tracker
        )
    )
    saved_mid = s_unint.get_rng_state()
    out_c1_u = list(
        sample_subbatches_with_midpoint_split(
            items, s_unint, _seeds, query_time=20.0, tracker=tracker
        )
    )
    assert out_c0_u[0][1].seed != out_c1_u[0][1].seed

    # Resumed after Chunk 0 -> Chunk 1 matches uninterrupted Chunk 1 bitwise
    s_res = HeteroNeighborSampler(fanout=[4, 2], seed=999)
    s_res.set_rng_state(saved_mid)
    out_c1_r = list(
        sample_subbatches_with_midpoint_split(
            items, s_res, _seeds, query_time=20.0, tracker=tracker
        )
    )
    assert out_c1_r[0][1].seed == out_c1_u[0][1].seed
    for r in ALL_RELATIONS:
        assert torch.equal(
            out_c1_r[0][1].subgraph_data[r].edge_index,
            out_c1_u[0][1].subgraph_data[r].edge_index,
        )


def test_chunk_seed_independent_of_pythonhashseed_across_processes() -> None:
    """Chunk seed derivation must not depend on PYTHONHASHSEED or Python built-in hash()."""
    seeds_out: list[tuple[int, int]] = []
    for hash_seed in ("101", "999999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        cmd = [
            sys.executable,
            "-c",
            (
                "from graphsentinel.graph.rng_state import derive_deterministic_chunk_seed; "
                "print(derive_deterministic_chunk_seed(42, 1, 100.0, 0, 0, 128), "
                "derive_deterministic_chunk_seed(42, 1, 100.0, 1, 0, 128))"
            ),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        a, b = (int(x) for x in res.stdout.strip().split())
        seeds_out.append((a, b))

    assert seeds_out[0] == seeds_out[1]
    assert seeds_out[0][0] != seeds_out[0][1]
    s_neg0 = derive_deterministic_chunk_seed(42, 1, -0.0, 0, 0, 128)
    s_pos0 = derive_deterministic_chunk_seed(42, 1, 0.0, 0, 0, 128)
    assert s_neg0 == s_pos0


def test_amp_v14_resume_restores_scaler_and_sampler_state(tmp_path: Path) -> None:
    """Under CUDA AMP, v1.4 checkpoint persists & restores GradScaler plus structured RNG state."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for AMP v1.4 persistence check")

    events = _build_dense_history_events()
    pipe_cfg = PipelineConfig(
        batch_size=4,
        fanout=[4, 3],
        num_negatives=1,
        seed=42,
        min_time=0,
        max_time=100,
        compact_tracker=True,
    )
    set_seed(42, deterministic=True)
    pipe = TemporalTrainingDataPipeline(pipe_cfg)
    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=1,
        batch_size=4,
        use_amp=True,
        device="cuda",
        seed=42,
        checkpoint_dir=str(tmp_path / "amp_ckpts"),
        log_dir=str(tmp_path / "amp_logs"),
    )
    engine = GNNTrainingEngine(
        cfg,
        neg_sampler=pipe.neg_generator,
        neighbor_sampler=pipe.sampler,
    )
    res = engine.fit(
        train_batch_generator_fn=lambda ep: (
            pipe.reset_epoch_tracker(),
            list(pipe.stream_batches(events)),
        )[1]
    )
    assert res.latest_checkpoint_path is not None
    loaded = engine.checkpoints.load(res.latest_checkpoint_path)
    assert loaded.schema_version == "1.4"
    assert loaded.scaler_state_dict is not None
    assert isinstance(loaded.neighbor_sampler_rng_state, dict)
    assert isinstance(loaded.neg_sampler_rng_state, dict)

    pipe_res = TemporalTrainingDataPipeline(pipe_cfg)
    cfg_res = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=2,
        batch_size=4,
        use_amp=True,
        device="cuda",
        seed=42,
        checkpoint_dir=str(tmp_path / "amp_ckpts"),
        log_dir=str(tmp_path / "amp_logs_res"),
        resume_checkpoint_path=str(res.latest_checkpoint_path),
    )
    eng_res = GNNTrainingEngine(
        cfg_res,
        neg_sampler=pipe_res.neg_generator,
        neighbor_sampler=pipe_res.sampler,
    )
    assert eng_res.scaler is not None
    assert eng_res.scaler.state_dict() == loaded.scaler_state_dict
    assert eng_res.current_epoch == 1
    assert torch.equal(
        pipe_res.sampler.get_rng_state()["state"],
        loaded.neighbor_sampler_rng_state["state"],
    )


def test_validator_streaming_assigns_distinct_chunk_seeds(tmp_path: Path) -> None:
    """ValidationEvaluator.evaluate_partition_streaming passes distinct chunk indices at same t."""
    tracker = TemporalGraphTracker(compact_mode=True)
    for i in range(15):
        tracker.stage_event(100, "U0", "H0", f"HD{i}")
    tracker.commit_timestamp_batch(100)

    # 4 events at identical validation timestamp VAL_START_TIME + 10 -> 2 chunks of batch_size=2
    val_events = [
        _ev(VAL_START_TIME + 10, "U0", "H0", "HD0"),
        _ev(VAL_START_TIME + 10, "U0", "H0", "HD1"),
        _ev(VAL_START_TIME + 10, "U0", "H0", "HD0"),
        _ev(VAL_START_TIME + 10, "U0", "H0", "HD1"),
    ]

    recorded_seeds: list[int] = []
    sampler = HeteroNeighborSampler(fanout=[4, 2], seed=42)
    orig_sample = sampler.sample_causal_neighborhood

    def _spy(*args: Any, **kwargs: Any) -> Any:
        sub = orig_sample(*args, **kwargs)
        recorded_seeds.append(sub.seed)
        return sub

    sampler.sample_causal_neighborhood = _spy  # type: ignore[method-assign]

    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "vc"),
        log_dir=str(tmp_path / "vl"),
    )
    engine = GNNTrainingEngine(cfg)
    val_res = engine.validator.evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=engine.model,
        scoring_head=engine.scoring_head,
        event_source=val_events,
        tracker=tracker,
        sampler=sampler,
        ground_truth_keys={(VAL_START_TIME + 10, "U0", "H0", "HD0")},
        batch_size=2,
        e_subbatch_target=90_000,
        authoritative_partition_positives=1,
        device="cpu",
    )
    assert val_res.total_val_events == 4
    assert len(recorded_seeds) == 2
    assert recorded_seeds[0] != recorded_seeds[1]
