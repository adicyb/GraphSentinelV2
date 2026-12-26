"""Phase 6.2.15 comprehensive tests for ClampedSegmentCosineLR, accumulation, AMP, and resume."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, CheckpointManager
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.engine import GNNTrainingEngine
from graphsentinel.training.optimizer import (
    CLAMPED_SEGMENT_COSINE_IMPL,
    ClampedSegmentCosineLR,
    OptimizerManager,
)
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.reproducibility import set_seed
from graphsentinel.training.validator import ValidationResult


class _TinyLinear(nn.Module):
    """Minimal module for deterministic scheduler and AMP unit tests."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 0.25]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.w * x).sum()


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


def _make_dummy_batch(query_time: float = 10.0) -> Any:
    """Create a real 6-relation TemporalTrainingBatch via TemporalTrainingDataPipeline."""
    events = [_ev(5, f"U{i % 2}", f"S{i % 2}", f"D{i}") for i in range(8)] + [
        _ev(max(6, int(query_time)), "U0", "S0", "D7")
    ]
    pipe = TemporalTrainingDataPipeline(
        PipelineConfig(batch_size=4, num_negatives=1, fanout=[4, 3], seed=42)
    )
    batches = list(pipe.stream_batches(events))
    return batches[-1]


def test_fixed_steps_exact_cosine_and_permanent_eta_min_clamping() -> None:
    """Verify exact analytical cosine trajectory and permanent eta_min clamping past T_max."""
    model = _TinyLinear()
    lr0 = 0.01
    eta_min = 1e-5
    t_max = 20
    cfg = TrainingConfig(
        optimizer_type="AdamW",
        learning_rate=lr0,
        min_lr=eta_min,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=2,
        total_optimizer_steps=t_max,
    )
    mgr = OptimizerManager([model], config=cfg, total_steps=t_max)
    sched = mgr.scheduler
    assert isinstance(sched, ClampedSegmentCosineLR)
    assert sched.T_max == t_max

    lrs = [mgr.current_lr]
    for step_idx in range(1, t_max * 3 + 5):
        mgr.zero_grad()
        loss = model(torch.ones(4))
        loss.backward()
        mgr.step_accumulation()
        cur = mgr.current_lr
        lrs.append(cur)
        if step_idx <= t_max:
            expected = eta_min + 0.5 * (lr0 - eta_min) * (
                1.0 + math.cos(math.pi * step_idx / t_max)
            )
            assert math.isclose(cur, expected, rel_tol=1e-12, abs_tol=1e-15)
        else:
            # Must NEVER rebound past original T_max
            assert cur == eta_min
            assert sched.locked_at_eta_min is True

    # Monotonic non-increasing across the entire trajectory (up to 3x T_max)
    for a, b in zip(lrs[:-1], lrs[1:], strict=True):
        assert b <= a + 1e-15


def test_variable_steps_more_and_fewer_than_t_max_and_c0_continuity() -> None:
    """Verify segment re-anchoring preserves C0 continuity under overshoot and undershoot."""
    # Case A: More steps per epoch than initial T_max (initial 10 steps/ep, actual 18, 22, 16)
    model_a = _TinyLinear()
    cfg_a = TrainingConfig(
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=3,
    )
    mgr_a = OptimizerManager([model_a], config=cfg_a, total_steps=30)
    sched_a = mgr_a.scheduler
    assert isinstance(sched_a, ClampedSegmentCosineLR)

    actual_ep_steps = [18, 22, 16]
    all_lrs_a: list[float] = [mgr_a.current_lr]
    for ep_idx, n_steps in enumerate(actual_ep_steps, start=1):
        mgr_a.on_epoch_start(ep_idx)
        lr_before_ep = mgr_a.current_lr
        ep_lrs: list[float] = []
        for _ in range(n_steps):
            loss = model_a(torch.ones(4))
            loss.backward()
            mgr_a.step_accumulation()
            ep_lrs.append(mgr_a.current_lr)
        # Monotonic decay within segment
        assert ep_lrs[0] <= lr_before_ep + 1e-15
        for x, y in zip(ep_lrs[:-1], ep_lrs[1:], strict=True):
            assert y <= x + 1e-15
        all_lrs_a.extend(ep_lrs)

        pre_anchor_lr = mgr_a.current_lr
        mgr_a.on_epoch_end(ep_idx)
        post_anchor_lr = mgr_a.current_lr
        # Exact C0 continuity at re-anchoring boundary
        assert math.isclose(pre_anchor_lr, post_anchor_lr, rel_tol=0.0, abs_tol=1e-15)
        if ep_idx < 3:
            assert math.isclose(
                sched_a.segment_start_lrs[0], pre_anchor_lr, rel_tol=0.0, abs_tol=1e-15
            )

    assert sched_a.steps_per_completed_epoch == actual_ep_steps
    # Original T_max=30 was passed midway through Epoch 2; schedule did NOT collapse at step 30
    assert all_lrs_a[30] > 1e-4
    # By Epoch 3 completion (56 steps vs adapted horizon 60), LR remains smoothly > eta_min
    assert all_lrs_a[-1] >= 1e-5
    # Advance remaining 4 steps to horizon=60 plus 10 extra steps -> permanently clamped at eta_min
    for step_offset in range(14):
        loss = model_a(torch.ones(4))
        loss.backward()
        mgr_a.step_accumulation()
        if step_offset >= 3:
            assert mgr_a.current_lr == 1e-5

    # Case B: Fewer steps than initial T_max (initial T_max=400 across 4 epochs, actual 10/epoch)
    model_b = _TinyLinear()
    cfg_b = TrainingConfig(
        learning_rate=0.01,
        min_lr=1e-6,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=4,
    )
    mgr_b = OptimizerManager([model_b], config=cfg_b, total_steps=400)
    sched_b = mgr_b.scheduler
    assert isinstance(sched_b, ClampedSegmentCosineLR)
    for ep_idx in range(1, 5):
        mgr_b.on_epoch_start(ep_idx)
        for _ in range(10):
            loss = model_b(torch.ones(4))
            loss.backward()
            mgr_b.step_accumulation()
        mgr_b.on_epoch_end(ep_idx)
    # Adapted smoothly down from 400 to 40, reaching exact min_lr at end of Epoch 4
    assert sched_b.adaptive_horizon_steps == 40
    assert math.isclose(mgr_b.current_lr, 1e-6, rel_tol=0.0, abs_tol=1e-12)


def test_gradient_accumulation_and_midpoint_subbatch_accounting(tmp_path: Path) -> None:
    """Verify complete/incomplete accumulation groups and generator vs list epoch parity."""
    # 1. Pipeline producing variable midpoint subbatches per input batch
    events: list[AuthEvent] = []
    # Warmup dense hub at t=10 so t=20 triggers multiple subbatches at small e_subbatch_target
    for h_i in range(25):
        events.append(_ev(10, f"U{h_i % 4}", f"S{h_i % 5}", f"D{h_i}"))
    for i in range(10):
        events.append(_ev(20, f"U{i % 4}", f"S{i % 5}", f"D{i % 15}"))

    pipe = TemporalTrainingDataPipeline(
        PipelineConfig(
            batch_size=5,
            fanout=[15, 10],
            num_negatives=1,
            seed=42,
            e_subbatch_target=25,  # forces multiple midpoint subbatches on t=20
        )
    )
    subbatches = list(pipe.stream_batches(events))
    # 25 events in t=10 and 10 in t=20; verify split occurred (> 3 batches)
    assert len(subbatches) >= 4
    # Verify exact anchor coverage across splits
    t20_anchors = [a.event_id for b in subbatches if b.query_time == 20.0 for a in b.anchor_events]
    assert len(t20_anchors) == 10
    assert len(set(t20_anchors)) == 10

    # 2. Verify list vs generator flushing parity under accum_steps=3 with incomplete trailing group
    total_b = len(subbatches)
    accum = 3
    expected_opt_steps = math.ceil(total_b / accum)

    def _run_with_source(use_gen: bool) -> tuple[int, list[torch.Tensor], list[float]]:
        set_seed(99, deterministic=True)
        cfg = TrainingConfig(
            model_type="graphsage",
            hidden_dim=16,
            num_layers=2,
            gradient_accumulation_steps=accum,
            learning_rate=0.01,
            min_lr=1e-6,
            num_epochs=1,
            total_optimizer_steps=expected_opt_steps,
            device="cpu",
            seed=99,
            checkpoint_dir=str(tmp_path / f"ckpt_{use_gen}"),
            log_dir=str(tmp_path / f"logs_{use_gen}"),
        )
        eng = GNNTrainingEngine(cfg, total_steps=expected_opt_steps)
        assert isinstance(eng.opt_manager.scheduler, ClampedSegmentCosineLR)
        src = (b for b in subbatches) if use_gen else list(subbatches)
        eng.train_epoch(epoch=1, batch_source=src)
        assert eng.opt_manager.current_accum_count == 0
        assert eng.opt_manager.total_optimizer_steps == expected_opt_steps
        assert eng.opt_manager.scheduler.cumulative_opt_steps == expected_opt_steps
        return (
            eng.opt_manager.total_optimizer_steps,
            [p.detach().clone() for p in eng.model.parameters()],
            list(eng.opt_manager.scheduler.current_lrs),
        )

    steps_l, params_l, lr_l = _run_with_source(False)
    steps_g, params_g, lr_g = _run_with_source(True)
    assert steps_l == steps_g == expected_opt_steps
    assert lr_l == lr_g
    for pa, pb in zip(params_l, params_g, strict=True):
        assert torch.allclose(pa, pb, atol=1e-7)


def test_amp_skipped_overflow_steps_do_not_advance_scheduler(tmp_path: Path) -> None:
    """Verify finite AMP steps advance scheduler whereas overflow-skipped steps do not."""
    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=2,
        total_optimizer_steps=10,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / "amp_ckpt"),
        log_dir=str(tmp_path / "amp_logs"),
    )
    engine = GNNTrainingEngine(cfg, total_steps=10)
    # Attach CPU GradScaler enabled to deterministically test AMP overflow & finite stepping
    engine.scaler = torch.amp.GradScaler("cpu", enabled=True)
    sched = engine.opt_manager.scheduler
    assert isinstance(sched, ClampedSegmentCosineLR)

    batch = _make_dummy_batch(10.0)

    # 1. Clean AMP step -> optimizer AND scheduler MUST advance from step 0 -> 1
    _, stepped_1 = engine.train_batch(batch, is_final_in_epoch=False)
    assert stepped_1 is True
    assert engine.opt_manager.total_optimizer_steps == 1
    assert sched.cumulative_opt_steps == 1
    lr_after_step1 = engine.opt_manager.current_lr
    assert lr_after_step1 < 0.01

    # 2. Simulate AMP overflow before flush -> optimizer SKIPPED, scheduler MUST NOT advance
    w_snapshot = [p.detach().clone() for p in engine.model.parameters()]
    for p in engine.opt_manager.parameters:
        p.grad = torch.full_like(p.data, float("inf"))
    engine.opt_manager.current_accum_count = 1
    # Flush overflowed accumulation window -> must reset grads without stepping scheduler
    stepped_overflow = engine._flush_accumulation()
    assert stepped_overflow is False
    assert engine.opt_manager.total_optimizer_steps == 1
    assert sched.cumulative_opt_steps == 1
    assert sched.current_epoch_opt_steps == 1
    assert engine.opt_manager.current_accum_count == 0
    assert engine.opt_manager.current_lr == lr_after_step1
    for p, w0 in zip(engine.model.parameters(), w_snapshot, strict=True):
        assert torch.equal(p.data, w0)
        assert p.grad is None

    # 3. Clean AMP step after backoff -> advances cleanly to step 2
    _, stepped_2 = engine.train_batch(batch, is_final_in_epoch=False)
    assert stepped_2 is True
    assert engine.opt_manager.total_optimizer_steps == 2
    assert sched.cumulative_opt_steps == 2
    assert engine.opt_manager.current_lr < lr_after_step1


def test_checkpoint_resume_mid_epoch_boundary_eta_min_and_extended_epochs(tmp_path: Path) -> None:
    """Verify exact LR & weight parity across mid-epoch, boundary, eta_min, and extended resumes."""
    # 1. Epoch-boundary save/resume & variable epoch step count mismatch vs initial T_max
    ep_counts = [6, 9, 5]  # total 20 steps vs initial T_max=12 across 3 epochs
    set_seed(7, deterministic=True)
    cfg_u = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=3,
        total_optimizer_steps=12,
        device="cpu",
        seed=7,
        checkpoint_dir=str(tmp_path / "unint_ckpts"),
        log_dir=str(tmp_path / "unint_logs"),
    )
    eng_u = GNNTrainingEngine(cfg_u, total_steps=12)
    b = _make_dummy_batch(10.0)
    unint_lrs: list[float] = []
    ckpt_after_ep1: Path | None = None

    for ep in (1, 2, 3):
        eng_u.train_epoch(ep, [b] * ep_counts[ep - 1])
        unint_lrs.append(eng_u.opt_manager.current_lr)
        if ep == 1:
            ck = eng_u.create_checkpoint(1, 0.5, "val_loss", 1, 0)
            ckpt_after_ep1 = eng_u.checkpoints.save(ck, filename="ep1.pt")

    assert ckpt_after_ep1 is not None
    assert eng_u.opt_manager.scheduler is not None
    s_u = eng_u.opt_manager.scheduler
    assert isinstance(s_u, ClampedSegmentCosineLR)
    assert s_u.steps_per_completed_epoch == ep_counts

    # Resume immediately after Epoch 1 re-anchor with same num_epochs=3
    cfg_r = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=3,
        total_optimizer_steps=12,
        device="cpu",
        seed=7,
        checkpoint_dir=str(tmp_path / "unint_ckpts"),
        log_dir=str(tmp_path / "res_logs"),
        resume_checkpoint_path=str(ckpt_after_ep1),
    )
    eng_r = GNNTrainingEngine(cfg_r, total_steps=12)
    assert isinstance(eng_r.opt_manager.scheduler, ClampedSegmentCosineLR)
    assert eng_r.opt_manager.scheduler.segment_start_step == 6
    res_lrs: list[float] = [unint_lrs[0]]
    for ep in (2, 3):
        eng_r.train_epoch(ep, [b] * ep_counts[ep - 1])
        res_lrs.append(eng_r.opt_manager.current_lr)

    assert res_lrs == pytest.approx(unint_lrs, abs=1e-12)
    assert eng_r.opt_manager.scheduler.state_dict() == s_u.state_dict()
    for p1, p2 in zip(eng_u.model.parameters(), eng_r.model.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-7)

    # 2. Mid-epoch save/resume with active gradient accumulation (accum=3, checkpoint at step 4)
    set_seed(11, deterministic=True)
    cfg_m1 = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=3,
        num_epochs=2,
        total_optimizer_steps=6,
        device="cpu",
        seed=11,
        checkpoint_dir=str(tmp_path / "mid_ckpts"),
        log_dir=str(tmp_path / "mid_logs"),
    )
    eng_m1 = GNNTrainingEngine(cfg_m1, total_steps=6)
    eng_m1.opt_manager.on_epoch_start(1)
    eng_m1.current_epoch = 1
    mid_batches = [_make_dummy_batch(10.0) for _ in range(7)]
    lrs_m1: list[float] = []
    ckpt_mid_path: Path | None = None
    for idx, mb in enumerate(mid_batches):
        eng_m1.train_batch(mb, is_final_in_epoch=(idx == len(mid_batches) - 1))
        lrs_m1.append(eng_m1.opt_manager.current_lr)
        if idx == 3:  # 1 opt step completed + 1 batch currently accumulated (count == 1)
            ck_mid = eng_m1.create_checkpoint(1, 0.5, "val_loss", 1, 0)
            ckpt_mid_path = eng_m1.checkpoints.save(ck_mid, filename="mid_ep1.pt")
    eng_m1.opt_manager.on_epoch_end(1)

    assert ckpt_mid_path is not None
    cfg_m2 = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=3,
        num_epochs=2,
        total_optimizer_steps=6,
        device="cpu",
        seed=11,
        checkpoint_dir=str(tmp_path / "mid_ckpts"),
        log_dir=str(tmp_path / "mid2_logs"),
        resume_checkpoint_path=str(ckpt_mid_path),
    )
    eng_m2 = GNNTrainingEngine(cfg_m2, total_steps=6)
    assert eng_m2.opt_manager.current_accum_count == 1
    assert eng_m2.opt_manager.total_optimizer_steps == 1
    lrs_m2 = list(lrs_m1[:4])
    for idx in range(4, len(mid_batches)):
        eng_m2.train_batch(mid_batches[idx], is_final_in_epoch=(idx == len(mid_batches) - 1))
        lrs_m2.append(eng_m2.opt_manager.current_lr)
    eng_m2.opt_manager.on_epoch_end(1)
    assert lrs_m2 == pytest.approx(lrs_m1, abs=1e-12)
    assert eng_m2.opt_manager.scheduler.state_dict() == eng_m1.opt_manager.scheduler.state_dict()  # type: ignore[union-attr]

    # 3. Resume after reaching eta_min keeps LR locked even when num_epochs extended
    cfg_eta = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=1,
        total_optimizer_steps=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "eta_ckpts"),
        log_dir=str(tmp_path / "eta_logs"),
    )
    eng_eta = GNNTrainingEngine(cfg_eta, total_steps=2)
    eng_eta.train_epoch(1, [b, b, b])  # overshoots T_max=2 cleanly -> locked at eta_min
    assert eng_eta.opt_manager.current_lr == 1e-5
    ck_eta = eng_eta.checkpoints.save(
        eng_eta.create_checkpoint(1, 0.5, "val_loss", 1, 0), filename="eta.pt"
    )
    cfg_eta_res = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=4,
        total_optimizer_steps=2,
        device="cpu",
        checkpoint_dir=str(tmp_path / "eta_ckpts"),
        log_dir=str(tmp_path / "eta_res_logs"),
        resume_checkpoint_path=str(ck_eta),
    )
    eng_eta_res = GNNTrainingEngine(cfg_eta_res, total_steps=2)
    eng_eta_res.train_epoch(2, [b, b])
    assert eng_eta_res.opt_manager.current_lr == 1e-5

    # 4. Extended epochs resume before eta_min re-anchors cleanly with C0 continuity
    loaded_ep1 = CheckpointManager(tmp_path / "unint_ckpts").load(ckpt_after_ep1)
    assert loaded_ep1.schema_version == CHECKPOINT_SCHEMA_VERSION
    assert loaded_ep1.scheduler_state_dict is not None
    assert loaded_ep1.scheduler_state_dict["scheduler_impl"] == CLAMPED_SEGMENT_COSINE_IMPL
    cfg_ext = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=6,  # doubled from 3 -> 6
        total_optimizer_steps=12,
        device="cpu",
        seed=7,
        checkpoint_dir=str(tmp_path / "unint_ckpts"),
        log_dir=str(tmp_path / "ext_logs"),
        resume_checkpoint_path=str(ckpt_after_ep1),
    )
    eng_ext = GNNTrainingEngine(cfg_ext, total_steps=12)
    assert isinstance(eng_ext.opt_manager.scheduler, ClampedSegmentCosineLR)
    assert math.isclose(eng_ext.opt_manager.current_lr, unint_lrs[0], rel_tol=0.0, abs_tol=1e-12)
    # 5 remaining epochs x 6 observed steps = 30 -> adaptive_horizon = 6 + 30 = 36
    assert eng_ext.opt_manager.scheduler.adaptive_horizon_steps == 36

    # 5. Cross-scheduler state rejection (legacy CosineAnnealingLR dict rejected cleanly)
    bad_state = {"T_max": 10, "eta_min": 1e-6, "base_lrs": [0.01], "last_epoch": 1}
    with pytest.raises(ValueError, match="Incompatible scheduler state implementation"):
        eng_ext.opt_manager.scheduler.load_state_dict(bad_state)


def test_edge_cases_one_step_empty_epochs_and_graphsage_gat_parity(tmp_path: Path) -> None:
    """Verify one-step epochs, zero-subbatch empty epochs, and GraphSAGE/GAT engine consistency."""
    # Zero accepted subbatches in Epoch 1 must NOT collapse Epoch 2 to T_rem=1!
    cfg_empty = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        learning_rate=0.01,
        min_lr=1e-5,
        scheduler_type="cosine",
        gradient_accumulation_steps=1,
        num_epochs=3,
        total_optimizer_steps=30,
        device="cpu",
        checkpoint_dir=str(tmp_path / "empty_ckpts"),
        log_dir=str(tmp_path / "empty_logs"),
    )
    eng_empty = GNNTrainingEngine(cfg_empty, total_steps=30)
    eng_empty.train_epoch(1, [])
    sched_e = eng_empty.opt_manager.scheduler
    assert isinstance(sched_e, ClampedSegmentCosineLR)
    assert sched_e.steps_per_completed_epoch == [0]
    assert sched_e.segment_end_step == 30  # preserves remaining initial budget safely
    assert eng_empty.opt_manager.current_lr == 0.01

    # 1-step epoch in Epoch 2 followed by Epoch 3
    b = _make_dummy_batch(10.0)
    eng_empty.train_epoch(2, [b])
    assert eng_empty.opt_manager.current_lr > 0.005

    # Both GraphSAGE and GAT bounded multi-epoch fit runs use ClampedSegmentCosineLR consistently
    for model_type in ("graphsage", "gat"):
        set_seed(42, deterministic=True)
        cfg = TrainingConfig(
            model_type=model_type,
            hidden_dim=32,
            num_layers=2,
            heads=4,
            head_dim=8,
            learning_rate=0.001,
            min_lr=1e-6,
            scheduler_type="cosine",
            gradient_accumulation_steps=2,
            num_epochs=3,
            patience=5,
            total_optimizer_steps=6,
            primary_metric="val_loss",
            metric_mode="min",
            device="cpu",
            seed=42,
            checkpoint_dir=str(tmp_path / f"{model_type}_ckpts"),
            log_dir=str(tmp_path / f"{model_type}_logs"),
        )
        eng = GNNTrainingEngine(cfg, total_steps=6)
        assert isinstance(eng.opt_manager.scheduler, ClampedSegmentCosineLR)
        eng.validate = (  # type: ignore[method-assign]
            lambda epoch, val_batches=None, val_ground_truth_keys=None: ValidationResult(
                epoch=epoch, val_loss=1.0 / float(epoch)
            )
        )
        # 5 batches per epoch, accum=2 -> ceil(5/2) = 3 steps/epoch (9 total > T_max=6)
        res = eng.fit(
            train_batch_generator_fn=lambda ep: [
                _make_dummy_batch(float(ep * 10 + i)) for i in range(5)
            ],
            val_batch_generator_fn=lambda: [b],
        )
        assert res.total_epochs_trained == 3
        assert res.total_optimizer_steps == 9
        assert eng.opt_manager.scheduler.steps_per_completed_epoch == [3, 3, 3]
        assert eng.opt_manager.scheduler.adaptive_horizon_steps == 9
        assert math.isclose(eng.opt_manager.current_lr, 1e-6, rel_tol=0.0, abs_tol=1e-12)
