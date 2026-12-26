"""Tests for Phase 7.1 additive GNN inference engine and bounded alert pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

import graphsentinel.detection as detection_pkg
from graphsentinel.detection.inference import (
    DEFAULT_ALERT_BUDGETS_PER_DAY,
    SCORE_DIRECTION,
    CheckpointPredictor,
    InferenceAlert,
    InferenceMetrics,
    InferenceRunResult,
    TemporalInferenceEngine,
    TopKAlertBuffer,
)
from graphsentinel.features.edge_standardizer import EdgeFeatureStandardizer
from graphsentinel.graph.rng_state import (
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
    serialize_torch_generator_v14,
)
from graphsentinel.graph.sampler import HeteroNeighborSampler, sample_subbatches_with_midpoint_split
from graphsentinel.graph.schema import ALL_RELATIONS, NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gat import HeteroGAT
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CheckpointManager, GNNCheckpoint
from graphsentinel.training.collator import map_triples_to_local
from graphsentinel.training.config import TrainingConfig
from graphsentinel.training.reproducibility import capture_rng_state
from graphsentinel.training.seeds import build_seeds_from_slice_np
from graphsentinel.training.stream_cache import (
    BinaryEventBatchIterator,
    build_d4_event_shards,
)


def _make_fitted_standardizer(train_end_time: float = 691200.0) -> EdgeFeatureStandardizer:
    std = EdgeFeatureStandardizer(train_end_time=train_end_time)
    torch.manual_seed(7)
    for rel in ALL_RELATIONS:
        obs = torch.rand((12, 4), dtype=torch.float32) + 0.1
        std.update(rel, obs, query_time=10.0)
    std.finalize()
    std.eval()
    return std


def _make_synthetic_checkpoint(
    tmp_path: Path,
    *,
    arch: str = "graphsage",
    schema_version: str = "1.4",
    with_standardizer: bool = True,
    train_end_time: float = 691200.0,
    seed: int = 42,
) -> tuple[Path, Path | None, TrainingConfig, Any, TripartiteEventScoringHead]:
    torch.manual_seed(seed)
    std: EdgeFeatureStandardizer | None = None
    std_path: Path | None = None
    if with_standardizer:
        std = _make_fitted_standardizer(train_end_time=train_end_time)
        std_path = tmp_path / "edge_standardizer.pt"
        std.save(std_path)

    cfg = TrainingConfig(
        model_type=arch,
        hidden_dim=16,
        num_layers=2,
        heads=4 if arch == "gat" else 4,
        head_dim=4 if arch == "gat" else 16,
        dropout=0.1,
        edge_embed_dim=8,
        negative_slope=0.2,
        batch_size=8,
        e_subbatch_target=90_000,
        device="cpu",
        standardizer_path=str(std_path) if std_path is not None else None,
        seed=seed,
    )

    if arch == "graphsage":
        model: Any = HeteroGraphSAGE(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            edge_standardizer=std,
        )
    else:
        model = HeteroGAT(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            head_dim=cfg.head_dim,
            edge_embed_dim=cfg.edge_embed_dim,
            dropout=cfg.dropout,
            negative_slope=cfg.negative_slope,
            edge_standardizer=std,
        )
    head = TripartiteEventScoringHead(
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        negative_slope=cfg.negative_slope,
    )

    ckpt_dir = tmp_path / f"ckpt_{arch}_{schema_version}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    neg_rng = (
        serialize_torch_generator_v14(
            gen,
            seed=seed,
            backend=TORCH_LEGACY_BACKEND,
            rng_algorithm=TORCH_GENERATOR_ALGORITHM,
        )
        if schema_version == "1.4"
        else gen.get_state() if schema_version == "1.3" else None
    )
    ckpt = GNNCheckpoint(
        schema_version=schema_version,
        model_architecture=arch,
        model_state_dict=model.state_dict(),
        scoring_head_state_dict=head.state_dict(),
        optimizer_state_dict={"state": {}, "param_groups": []},
        scheduler_state_dict=None,
        epoch=1,
        global_step=10,
        best_metric_value=0.0,
        best_metric_name="recall_at_100",
        config=cfg.to_dict(),
        rng_states=capture_rng_state(),
        standardizer_provenance=std.provenance_metadata if std is not None else None,
        neg_sampler_rng_state=neg_rng,
        neighbor_sampler_rng_state=neg_rng,
    )
    mgr = CheckpointManager(ckpt_dir)
    ckpt_path = mgr.save(ckpt, filename="checkpoint_best.pt", is_best=False)
    return ckpt_path, std_path, cfg, model, head


class TestStage1CheckpointPredictorAndAlert:
    """Stage 1 tests: checkpoint loading (v1.0-v1.4), standardizer verification, InferenceAlert."""

    @pytest.mark.parametrize("schema_version", ["1.0", "1.1", "1.2", "1.3", "1.4"])
    @pytest.mark.parametrize("arch", ["graphsage", "gat"])
    def test_load_all_schema_versions_and_prediction_parity(
        self, tmp_path: Path, schema_version: str, arch: str
    ) -> None:
        ckpt_path, std_path, cfg, orig_model, orig_head = _make_synthetic_checkpoint(
            tmp_path, arch=arch, schema_version=schema_version, with_standardizer=True
        )
        predictor = CheckpointPredictor.from_checkpoint(
            ckpt_path,
            standardizer_path=std_path,
            device="cpu",
            strict_d4_standardizer=True,
        )
        assert predictor.checkpoint.schema_version == schema_version
        assert predictor.model_architecture == arch

        tracker = TemporalGraphTracker(compact_mode=True)
        tracker.stage_event(10, "U1", "C1", "C2")
        tracker.commit_timestamp_batch(10)

        u_id = tracker.indexer.intern_user("U2")
        s_id = tracker.indexer.intern_host("C1")
        d_id = tracker.indexer.intern_host("C2")
        tracker.stage_event(20, "U2", "C1", "C2")

        import numpy as np

        cand = np.array([[u_id, s_id, d_id]], dtype=np.int64)
        sampler = HeteroNeighborSampler(fanout=[15, 10], seed=42)
        sub_batches = list(
            sample_subbatches_with_midpoint_split(
                items=range(1),
                sampler=sampler,
                build_seeds_fn=lambda idx: build_seeds_from_slice_np(idx, cand),
                query_time=20.0,
                tracker=tracker,
                e_subbatch_target=90_000,
            )
        )
        assert len(sub_batches) == 1
        _, subgraph = sub_batches[0]
        sg_data = subgraph.subgraph_data
        local = map_triples_to_local(
            sg_data[NODE_USER].node_id,
            sg_data[NODE_HOST].node_id,
            torch.from_numpy(cand),
        )
        s_compat, s_anom = predictor.score_subgraph(
            subgraph, local[:, 0], local[:, 1], local[:, 2]
        )

        orig_model.eval()
        orig_head.eval()
        with torch.no_grad():
            hu, hs, hd = orig_model(
                subgraph,
                user_indices=local[:, 0],
                src_host_indices=local[:, 1],
                dst_host_indices=local[:, 2],
            )
            ref_compat = orig_head(hu, hs, hd).squeeze(-1)
        assert torch.allclose(s_compat, ref_compat, atol=1e-6)
        assert torch.allclose(s_anom, -s_compat, atol=1e-7)

    def test_unstandardized_checkpoint_and_mismatched_standardizer_rejection(
        self, tmp_path: Path
    ) -> None:
        # Unstandardized checkpoint loads cleanly without standardizer_path
        unstd_ckpt, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path / "unstd", arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        pred_unstd = CheckpointPredictor.from_checkpoint(unstd_ckpt, device="cpu")
        assert pred_unstd.standardizer is None

        # Passing an external standardizer to an unstandardized checkpoint must fail
        other_std = EdgeFeatureStandardizer(train_end_time=691200.0)
        for rel in ALL_RELATIONS:
            other_std.update(rel, torch.full((5, 4), 9.5, dtype=torch.float32), query_time=10.0)
        other_std.finalize()
        other_std_path = tmp_path / "other_std.pt"
        other_std.save(other_std_path)
        with pytest.raises(ValueError, match="Standardizer mismatch"):
            CheckpointPredictor.from_checkpoint(
                unstd_ckpt, standardizer_path=other_std_path, device="cpu"
            )

        # Passing a mismatched external standardizer to a standardized checkpoint must fail
        std_ckpt, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path / "std", arch="gat", schema_version="1.4", with_standardizer=True
        )
        with pytest.raises(ValueError, match="Standardizer tensor mismatch|count mismatch"):
            CheckpointPredictor.from_checkpoint(
                std_ckpt, standardizer_path=other_std_path, device="cpu"
            )

    def test_strict_d4_standardizer_opt_out(self, tmp_path: Path) -> None:
        ckpt_path, std_path, _, _, _ = _make_synthetic_checkpoint(
            tmp_path,
            arch="graphsage",
            schema_version="1.4",
            with_standardizer=True,
            train_end_time=500.0,
        )
        with pytest.raises(ValueError, match="frozen D4"):
            CheckpointPredictor.from_checkpoint(
                ckpt_path, standardizer_path=std_path, strict_d4_standardizer=True
            )
        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, standardizer_path=std_path, strict_d4_standardizer=False
        )
        assert pred.standardizer is not None

    def test_inference_alert_to_scored_event_and_sort_key(self) -> None:
        alert = InferenceAlert(
            time=700000,
            day_index=8,
            split=SplitPartition.VAL,
            src_user="U1@DOM1",
            dst_user="U1@DOM1",
            src_computer="C1",
            dst_computer="C2",
            auth_type="Kerberos",
            logon_type="Network",
            orientation="LogOn",
            result="Success",
            modality_mask=(1, 0, 0),
            event_id="HeteroGAT_700000_U1@DOM1_C1_C2",
            model_name="HeteroGAT",
            model_architecture="gat",
            checkpoint_path="ckpt.pt",
            checkpoint_sha256="abc",
            checkpoint_schema_version="1.4",
            checkpoint_epoch=2,
            compatibility_score=-0.25,
            anomaly_score=0.25,
            stream_seq=5,
            line_no=101,
        ).with_rank(42, budgets_per_day=(50, 100, 500, 1000))

        se = alert.to_scored_event()
        assert se.sort_key == alert.sort_key
        assert alert.rank == 42
        assert alert.in_budgets == (50, 100, 500, 1000)
        d = alert.to_dict()
        assert math.isclose(d["anomaly_score"], -d["compatibility_score"])
        assert d["stream_seq"] == 5
        assert d["line_no"] == 101


def _make_sample_alert(
    time: int,
    user: str,
    src: str,
    dst: str,
    compat_score: float,
    seq: int = 0,
    event_id: str | None = None,
) -> InferenceAlert:
    day_idx = time // 86400
    eid = event_id or f"HeteroGAT_{time}_{user}_{src}_{dst}"
    return InferenceAlert(
        time=time,
        day_index=day_idx,
        split=SplitPartition.TRAIN if time < 691200 else SplitPartition.VAL,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
        modality_mask=(1, 0, 0),
        event_id=eid,
        model_name="HeteroGAT",
        model_architecture="gat",
        checkpoint_path="ckpt.pt",
        checkpoint_sha256="deadbeef",
        checkpoint_schema_version="1.4",
        checkpoint_epoch=1,
        compatibility_score=float(compat_score),
        anomaly_score=-float(compat_score),
        stream_seq=seq,
        line_no=seq + 1,
    )


class TestStage2TopKAlertBuffer:
    """Stage 2 tests: bounded top-K parity, deterministic tie-breaking, budgets, JSONL export."""

    def test_exact_topk_parity_across_multiple_days_and_prunes(self, tmp_path: Path) -> None:
        import random

        rng = random.Random(1234)
        budgets = (50, 100, 500, 1000)
        buf = TopKAlertBuffer(budgets_per_day=budgets, prune_threshold=1500)

        all_alerts: list[InferenceAlert] = []
        # Day 0: 2500 events (> prune_threshold), Day 8: 1200 events (> k_max=1000)
        for idx in range(2500):
            compat = rng.uniform(-5.0, 5.0)
            a = _make_sample_alert(
                time=100 + (idx % 200),
                user=f"U{idx % 37}@DOM1",
                src=f"C{idx % 19}",
                dst=f"C{(idx * 3) % 53}",
                compat_score=compat,
                seq=idx,
            )
            all_alerts.append(a)
            buf.add(a)

        for idx in range(1200):
            compat = rng.uniform(-5.0, 5.0)
            a = _make_sample_alert(
                time=691200 + (idx % 100),
                user=f"V{idx % 29}@DOM1",
                src=f"S{idx % 13}",
                dst=f"D{idx % 41}",
                compat_score=compat,
                seq=2500 + idx,
            )
            all_alerts.append(a)
            buf.add(a)

        assert buf.max_buffer_len_observed <= 1500
        ranked = buf.finalize()
        assert buf.total_candidates == 3700
        assert buf.evicted_count == (2500 - 1000) + (1200 - 1000)
        assert buf.daily_candidate_counts == {0: 2500, 8: 1200}
        assert buf.daily_alert_counts == {0: 1000, 8: 1000}

        # Exact parity vs naive full sort per day
        for day_idx, total_expected in ((0, 2500), (8, 1200)):
            naive = sorted(
                [a for a in all_alerts if a.day_index == day_idx],
                key=lambda x: (x.sort_key, x.stream_seq),
            )[:1000]
            got = ranked[day_idx]
            assert len(got) == 1000
            assert len(naive) == 1000 and total_expected > 1000
            for rank_i, (g, n) in enumerate(zip(got, naive, strict=True), start=1):
                assert g.sort_key == n.sort_key
                assert g.stream_seq == n.stream_seq
                assert g.rank == rank_i
                assert g.in_budgets == tuple(b for b in budgets if rank_i <= b)

        # Filtering for K=50, 100, 500, 1000
        assert len(buf.get_alerts(k=50, day_index=0)) == 50
        assert len(buf.get_alerts(k=100)) == 200
        assert len(buf.get_alerts(k=500, day_index=8)) == 500
        assert len(buf.get_alerts(k=1000)) == 2000

        # JSONL unified export
        out_jsonl = tmp_path / "alerts.jsonl"
        buf.export_jsonl(out_jsonl)
        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2000
        first_rec = json.loads(lines[0])
        assert first_rec["day_index"] == 0
        assert first_rec["rank"] == 1
        assert first_rec["in_budgets"] == [50, 100, 500, 1000]
        assert math.isclose(first_rec["anomaly_score"], -first_rec["compatibility_score"])

        # Filtered export K=50
        out_k50 = tmp_path / "alerts_k50.jsonl"
        buf.export_jsonl(out_k50, k=50)
        assert len(out_k50.read_text(encoding="utf-8").splitlines()) == 100

    def test_tie_breaking_uses_six_field_sort_key_deterministically(self) -> None:
        buf = TopKAlertBuffer(budgets_per_day=(50, 100))
        a1 = _make_sample_alert(200, "U_B", "C1", "C2", compat_score=-1.0, seq=0)
        a2 = _make_sample_alert(100, "U_Z", "C9", "C9", compat_score=-1.0, seq=1)
        a3 = _make_sample_alert(100, "U_A", "C2", "C1", compat_score=-1.0, seq=2)
        a4 = _make_sample_alert(100, "U_A", "C1", "C9", compat_score=-1.0, seq=3)
        a5 = _make_sample_alert(100, "U_A", "C1", "C2", compat_score=-1.0, seq=4)
        for item in (a1, a2, a3, a4, a5):
            buf.add(item)

        ordered = buf.get_alerts()
        assert [a.stream_seq for a in ordered] == [4, 3, 2, 1, 0]
        assert [a.rank for a in ordered] == [1, 2, 3, 4, 5]

    def test_memory_bounded_under_large_stream_and_validation_guards(self) -> None:
        buf = TopKAlertBuffer(budgets_per_day=(50, 100))
        for i in range(6000):
            buf.add(
                _make_sample_alert(
                    time=10 + i,
                    user=f"U{i % 10}",
                    src="C1",
                    dst=f"C{i % 20}",
                    compat_score=float(i % 50) - 25.0,
                    seq=i,
                )
            )
        assert buf.max_buffer_len_observed <= 2048
        alerts = buf.get_alerts(k=100)
        assert len(alerts) == 100
        assert buf.evicted_count == 5900

        with pytest.raises(ValueError, match="k_max"):
            buf.get_alerts(k=500)
        with pytest.raises(RuntimeError, match="finalize"):
            buf.add(_make_sample_alert(7000, "U1", "C1", "C2", -1.0, seq=9999))


def _ev(
    t: int,
    user: str,
    src: str,
    dst: str,
    *,
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    orientation: str = "LogOn",
    result: str = "Success",
) -> AuthEvent:
    return AuthEvent(
        time=t,
        src_user=user,
        dst_user=user,
        src_computer=src,
        dst_computer=dst,
        auth_type=auth_type,
        logon_type=logon_type,
        orientation=orientation,
        result=result,
    )


def _format_lanl_line(ev: AuthEvent) -> str:
    return (
        f"{ev.time},{ev.src_user},{ev.dst_user},{ev.src_computer},{ev.dst_computer},"
        f"{ev.auth_type},{ev.logon_type},{ev.orientation},{ev.result}"
    )


class TestStage3TemporalInferenceEngine:
    def test_public_exports_match_inference_module(self) -> None:
        assert detection_pkg.CheckpointPredictor is CheckpointPredictor
        assert detection_pkg.InferenceAlert is InferenceAlert
        assert detection_pkg.InferenceMetrics is InferenceMetrics
        assert detection_pkg.InferenceRunResult is InferenceRunResult
        assert detection_pkg.TemporalInferenceEngine is TemporalInferenceEngine
        assert detection_pkg.TopKAlertBuffer is TopKAlertBuffer
        assert detection_pkg.DEFAULT_ALERT_BUDGETS_PER_DAY == DEFAULT_ALERT_BUDGETS_PER_DAY
        assert detection_pkg.SCORE_DIRECTION == SCORE_DIRECTION

    def test_causal_future_isolation_and_equal_timestamp_atomicity(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        prefix_and_t100 = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(20, "U2@DOM1", "C2", "C3"),
            _ev(100, "U1@DOM1", "C1", "C3"),
            _ev(100, "U1@DOM1", "C3", "C4"),
            _ev(100, "U2@DOM1", "C1", "C2"),
        ]
        stream_a = [*prefix_and_t100, _ev(200, "U3@DOM1", "C5", "C6")]
        stream_b = [
            *prefix_and_t100,
            _ev(200, "U1@DOM1", "C1", "C2"),
            _ev(201, "U9@DOM1", "C8", "C9"),
        ]

        res_by_cfg: list[list[tuple[float, float, str]]] = []
        for stream, bs in [(stream_a, 1), (stream_a, 2), (stream_a, 10), (stream_b, 2)]:
            pred = CheckpointPredictor.from_checkpoint(
                ckpt_path, device="cpu", strict_d4_standardizer=False
            )
            eng = TemporalInferenceEngine(pred, batch_size=bs, e_subbatch_target=None, seed=42)
            res = eng.run(stream, max_time=150 if stream is stream_a and bs == 10 else 250)
            prefix_scores = [
                (a.compatibility_score, a.anomaly_score, a.event_id)
                for a in sorted(res.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
                if a.time <= 100
            ]
            res_by_cfg.append(prefix_scores)

        ref = res_by_cfg[0]
        assert len(ref) == 5
        # Future-event mutation at identical batch_size must be bit-identical
        assert res_by_cfg[1] == res_by_cfg[3]
        # Varying batch_size changes PyTorch GEMM batch dimension (1 ULP float32 tolerance)
        for candidate in res_by_cfg[1:]:
            assert [x[2] for x in candidate] == [x[2] for x in ref]
            for (c_c, c_a, _), (r_c, r_a, _) in zip(candidate, ref, strict=True):
                assert math.isclose(c_c, r_c, rel_tol=0, abs_tol=1e-6)
                assert math.isclose(c_a, r_a, rel_tol=0, abs_tol=1e-6)

    def test_midpoint_subbatch_no_drops_and_no_future_leak(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="gat", schema_version="1.4", with_standardizer=False
        )
        events: list[AuthEvent] = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(20, "U2@DOM1", "C2", "C3"),
            _ev(30, "U3@DOM1", "C3", "C4"),
            _ev(40, "U1@DOM1", "C2", "C4"),
        ]
        # Equal timestamp t=50 with shared entities so subbatch splitting splits across t=50
        for i in range(12):
            events.append(
                _ev(50, f"U{(i % 3) + 1}@DOM1", f"C{(i % 4) + 1}", f"C{((i + 1) % 4) + 1}")
            )
        events.append(_ev(60, "U1@DOM1", "C1", "C4"))

        pred_ref = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_ref = TemporalInferenceEngine(
            pred_ref, batch_size=128, e_subbatch_target=None, seed=7
        ).run(events)

        pred_split = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_split = TemporalInferenceEngine(
            pred_split, batch_size=128, e_subbatch_target=4, seed=7
        ).run(events)

        assert res_split.metrics.midpoint_subbatch_splits > 0
        assert res_split.metrics.scored_events == len(events)
        assert res_ref.metrics.scored_events == len(events)

        seq_ref = sorted(res_ref.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        seq_split = sorted(res_split.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        assert [a.event_id for a in seq_split] == [a.event_id for a in seq_ref]
        for a_s, a_r in zip(seq_split, seq_ref, strict=True):
            assert math.isclose(
                a_s.compatibility_score, a_r.compatibility_score, rel_tol=0, abs_tol=1e-6
            )
            assert math.isclose(a_s.anomaly_score, a_r.anomaly_score, rel_tol=0, abs_tol=1e-6)

    def test_cold_start_frozen_vocab_non_logon_invalid_and_backward_time(
        self, tmp_path: Path
    ) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        eng = TemporalInferenceEngine(pred, batch_size=4, seed=11)

        raw_file = tmp_path / "synthetic_auth.txt"
        raw_lines = [
            _format_lanl_line(_ev(10, "U1@DOM1", "C1", "C2", orientation="LogOn")),
            _format_lanl_line(_ev(15, "U1@DOM1", "C1", "C2", orientation="LogOff")),
            "not,enough,fields",
            _format_lanl_line(_ev(20, "U_COLD@DOM1", "C_COLD_S", "C_COLD_D", orientation="LogOn")),
            _format_lanl_line(_ev(30, "U_COLD@DOM1", "C_COLD_S", "C_COLD_D", orientation="LogOn")),
        ]
        raw_file.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

        prefix = [_ev(5, "U1@DOM1", "C1", "C2")]
        jsonl_path = tmp_path / "alerts" / "top1000.jsonl"
        metrics_path = tmp_path / "alerts" / "metrics.json"

        res = eng.run(
            raw_file,
            prefix_history_source=prefix,
            freeze_after_prefix=True,
            output_jsonl_path=jsonl_path,
            output_metrics_path=metrics_path,
        )

        m = res.metrics
        assert m.total_input_events == 5
        assert m.eligible_logon_events == 3
        assert m.skipped_non_logon_events == 1
        assert m.rejected_or_invalid_events == 1
        assert m.scored_events == 3
        assert m.cold_start_user_events == 1
        assert m.cold_start_src_host_events == 1
        assert m.cold_start_dst_host_events == 1
        assert m.unique_cold_start_users == 1
        assert m.unique_cold_start_hosts == 2
        assert m.timestamps_committed == 3
        assert jsonl_path.exists()
        assert metrics_path.exists()

        raw_recs = jsonl_path.read_text(encoding="utf-8").splitlines()
        exported = [json.loads(line) for line in raw_recs]
        assert len(exported) == 3
        for rec in exported:
            assert math.isclose(rec["anomaly_score"], -rec["compatibility_score"])
            assert rec["model_architecture"] == "graphsage"
            assert rec["checkpoint_schema_version"] == "1.4"
            assert rec["line_no"] in (1, 4, 5)
            assert "stream_seq" in rec

        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert metrics_payload["labels_used"] is False
        assert metrics_payload["test_partition_protected"] is True

        # Backward timestamp must be rejected strictly
        with pytest.raises(ValueError, match="Chronological|non-decreasing|backward"):
            eng.run([_ev(50, "U1@DOM1", "C1", "C2"), _ev(40, "U1@DOM1", "C1", "C2")])

    def test_state_restoration_and_prefix_replay_parity(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        prefix_events = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(20, "U2@DOM1", "C2", "C3"),
            _ev(30, "U1@DOM1", "C3", "C1"),
        ]
        target_events = [
            _ev(40, "U1@DOM1", "C1", "C3"),
            _ev(50, "U3@DOM1", "C4", "C2"),
        ]

        # Run 1: contiguous run from scratch over prefix + target
        pred1 = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_full = TemporalInferenceEngine(pred1, batch_size=2, seed=99).run(
            prefix_events + target_events
        )
        full_target_alerts = [
            (a.compatibility_score, a.event_id)
            for a in sorted(res_full.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
            if a.time >= 40
        ]

        # Run 2: replay prefix first, capture state dict & .pt file, restore into target run
        pred_prefix = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_prefix = TemporalInferenceEngine(pred_prefix, batch_size=2, seed=99).run(prefix_events)
        state_file = tmp_path / "graph_state.pt"
        torch.save(res_prefix.tracker.to_state_dict(), state_file)

        pred2 = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_restored = TemporalInferenceEngine(pred2, batch_size=2, seed=99).run(
            target_events, initial_graph_state=state_file
        )
        restored_alerts = [
            (a.compatibility_score, a.event_id)
            for a in sorted(res_restored.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
        ]

        # Run 3: direct prefix_history_source replay inside engine.run()
        pred3 = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_replay = TemporalInferenceEngine(pred3, batch_size=2, seed=99).run(
            target_events, prefix_history_source=prefix_events
        )
        replay_alerts = [
            (a.compatibility_score, a.event_id)
            for a in sorted(res_replay.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
        ]

        assert restored_alerts == full_target_alerts
        assert replay_alerts == full_target_alerts

    def test_binary_stream_cache_parity_and_test_partition_protection(
        self, tmp_path: Path
    ) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        events = [
            _ev(100, "U1@DOM1", "C1", "C2"),
            _ev(200, "U2@DOM1", "C2", "C3"),
            _ev(700000, "U1@DOM1", "C1", "C3"),
            _ev(700000, "U3@DOM1", "C4", "C2"),
            _ev(1050000, "U1@DOM1", "C1", "C2"),  # Test event in shard builder
        ]
        raw_path = tmp_path / "lanl_mini.txt"
        raw_path.write_text(
            "\n".join(_format_lanl_line(e) for e in events) + "\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "mini_cache"
        build_d4_event_shards(raw_path, cache_dir, verify_source=False)

        # Prefix train via BinaryEventBatchIterator + score val via BinaryEventBatchIterator
        train_it = BinaryEventBatchIterator(cache_dir, split="train", verify_checksum=True)
        val_it = BinaryEventBatchIterator(cache_dir, split="val", verify_checksum=True)
        pred_bin = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_bin = TemporalInferenceEngine(pred_bin, batch_size=128, seed=13).run(
            val_it, prefix_history_source=train_it
        )

        # Compare against raw stream with prefix replay
        pred_raw = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_raw = TemporalInferenceEngine(pred_raw, batch_size=128, seed=13).run(
            events[2:4], prefix_history_source=events[:2]
        )

        bin_scores = sorted(res_bin.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
        raw_scores = sorted(res_raw.alerts_buffer.get_alerts(), key=lambda x: x.stream_seq)
        assert len(bin_scores) == 2
        assert [a.line_no for a in bin_scores] == [3, 4]
        for b_a, r_a in zip(bin_scores, raw_scores, strict=True):
            assert math.isclose(
                b_a.compatibility_score, r_a.compatibility_score, rel_tol=0, abs_tol=1e-6
            )

        # Test partition must always be blocked in Phase 7.1
        test_it = BinaryEventBatchIterator(cache_dir, split="test", verify_checksum=True)
        with pytest.raises(ValueError, match="Test partition"):
            TemporalInferenceEngine(pred_raw).run(test_it)
        with pytest.raises(ValueError, match="Test partition"):
            TemporalInferenceEngine(pred_raw).run(events, min_time=1036800, max_time=1040000)
        with pytest.raises(ValueError, match="Test partition"):
            TemporalInferenceEngine(pred_raw).run([_ev(1050000, "U1@DOM1", "C1", "C2")])
        with pytest.raises(ValueError, match="Test partition"):
            TemporalInferenceEngine(pred_raw).run(
                [_ev(700000, "U1@DOM1", "C1", "C2")],
                prefix_history_source=test_it,
            )

    def test_no_evaluator_or_redteam_dependency_and_synthetic_memory_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import graphsentinel.evaluation.streaming_eval as streaming_eval_mod
        import graphsentinel.training.validator as validator_mod

        def _forbidden(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("Evaluator must not be called during Phase 7.1 inference!")

        monkeypatch.setattr(validator_mod, "ValidationEvaluator", _forbidden)
        monkeypatch.setattr(streaming_eval_mod, "StreamingPartitionEvaluator", _forbidden)

        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="gat", schema_version="1.4", with_standardizer=False
        )
        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        eng = TemporalInferenceEngine(pred, batch_size=32, e_subbatch_target=90_000, seed=5)
        stream = [
            _ev(100 + i, f"U{i % 8}@DOM1", f"C{i % 10}", f"C{(i + 3) % 10}")
            for i in range(300)
        ]
        res = eng.run(stream, budgets_per_day=(50, 100))

        m = res.metrics
        assert m.scored_events == 300
        assert m.retained_alerts == 100
        assert m.evicted_low_score_events == 200
        assert m.daily_candidate_counts == {0: 300}
        assert m.daily_alert_counts == {0: 100}
        assert m.throughput_events_per_sec > 0.0
        assert m.peak_rss_mb > 0.0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_parity_and_vram_tracking(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        events = [
            _ev(10 + i * 5, f"U{i % 4}@DOM1", f"C{i % 5}", f"C{(i + 2) % 5}")
            for i in range(25)
        ]
        pred_cpu = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        res_cpu = TemporalInferenceEngine(pred_cpu, batch_size=8, seed=19).run(events)

        pred_cuda = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cuda", strict_d4_standardizer=False
        )
        res_cuda = TemporalInferenceEngine(pred_cuda, batch_size=8, seed=19).run(events)

        assert res_cuda.metrics.peak_gpu_memory_mb is not None
        assert res_cuda.metrics.peak_gpu_memory_mb > 0.0
        s_cpu = sorted(res_cpu.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        s_cuda = sorted(res_cuda.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        for a_cpu, a_cuda in zip(s_cpu, s_cuda, strict=True):
            assert math.isclose(
                a_cpu.compatibility_score,
                a_cuda.compatibility_score,
                rel_tol=1e-4,
                abs_tol=1e-4,
            )


class TestPhase71CorrectiveAuditFixes:
    def test_binary_and_chronological_max_events_preserve_timestamp_atomicity(
        self, tmp_path: Path
    ) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        # 3 timestamp groups: t=10 (4 events), t=20 (4 events), t=30 (3 events)
        events = [
            _ev(10, "U1@DOM1", "C1", "C2"),
            _ev(10, "U2@DOM1", "C2", "C3"),
            _ev(10, "U3@DOM1", "C3", "C4"),
            _ev(10, "U1@DOM1", "C2", "C4"),
            _ev(20, "U1@DOM1", "C1", "C3"),
            _ev(20, "U2@DOM1", "C1", "C4"),
            _ev(20, "U3@DOM1", "C2", "C1"),
            _ev(20, "U4@DOM1", "C4", "C1"),
            _ev(30, "U1@DOM1", "C3", "C2"),
            _ev(30, "U2@DOM1", "C4", "C3"),
            _ev(30, "U3@DOM1", "C1", "C4"),
        ]
        raw_path = tmp_path / "max_ev_stream.txt"
        raw_path.write_text(
            "\n".join(_format_lanl_line(e) for e in events) + "\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "max_ev_cache"
        build_d4_event_shards(raw_path, cache_dir, verify_source=False)

        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        # batch_size=2 splits every timestamp group across two slices [2, 2]
        eng = TemporalInferenceEngine(pred, batch_size=2, seed=21)

        with pytest.raises(ValueError, match="non-negative"):
            eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=-1)

        res_zero = eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=0)
        assert res_zero.metrics.scored_events == 0
        assert res_zero.metrics.eligible_logon_events == 0
        assert res_zero.metrics.timestamps_committed == 0
        assert res_zero.metrics.stopped_by_max_events is True
        assert res_zero.metrics.max_events_limit == 0

        # Full unconstrained reference
        res_all = eng.run(BinaryEventBatchIterator(cache_dir, split="train"))
        ref_seq = sorted(res_all.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        assert len(ref_seq) == 11

        # Limit < group size (max_events=2 < 4 at t=10) still completes full t=10 group (4)
        res_below = eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=2)
        assert res_below.metrics.total_input_events == 4
        assert res_below.metrics.eligible_logon_events == 4
        assert res_below.metrics.scored_events == 4
        assert res_below.metrics.timestamps_committed == 1
        assert res_below.metrics.max_events_limit == 2
        assert res_below.metrics.stopped_by_max_events is True
        below_seq = sorted(res_below.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        assert [a.line_no for a in below_seq] == [1, 2, 3, 4]
        assert [a.compatibility_score for a in below_seq] == [
            a.compatibility_score for a in ref_seq[:4]
        ]

        # Limit == group size (max_events=4 == 4 at t=10)
        res_exact = eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=4)
        assert res_exact.metrics.scored_events == 4
        assert res_exact.metrics.timestamps_committed == 1
        assert res_exact.metrics.stopped_by_max_events is True

        # Limit > group 1 and inside multi-slice t=20 (max_events=6 -> completes t=20 -> 8)
        res_mid = eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=6)
        assert res_mid.metrics.total_input_events == 8
        assert res_mid.metrics.eligible_logon_events == 8
        assert res_mid.metrics.scored_events == 8
        assert res_mid.metrics.timestamps_committed == 2
        assert res_mid.metrics.stopped_by_max_events is True
        mid_seq = sorted(res_mid.alerts_buffer.get_alerts(), key=lambda a: a.stream_seq)
        assert [a.line_no for a in mid_seq] == list(range(1, 9))
        assert [a.compatibility_score for a in mid_seq] == [
            a.compatibility_score for a in ref_seq[:8]
        ]

        # Limit above entire stream (max_events=50)
        res_above = eng.run(BinaryEventBatchIterator(cache_dir, split="train"), max_events=50)
        assert res_above.metrics.scored_events == 11
        assert res_above.metrics.timestamps_committed == 3
        assert res_above.metrics.stopped_by_max_events is False

        # Chronological iterable path enforces matching timestamp-atomic max_events=6 -> 8
        res_chron = eng.run(events, max_events=6)
        assert res_chron.metrics.eligible_logon_events == 8
        assert res_chron.metrics.scored_events == 8
        assert res_chron.metrics.timestamps_committed == 2
        assert res_chron.metrics.stopped_by_max_events is True

    def test_restored_graph_state_temporal_integrity_validation(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        eng = TemporalInferenceEngine(pred, batch_size=4, seed=7)

        # 1. Empty tracker passes structural validation
        empty_tracker = TemporalGraphTracker(compact_mode=True)
        restored_empty = TemporalInferenceEngine.restore_tracker(empty_tracker)
        assert restored_empty.last_committed_time == -1.0

        # 2. Valid pre-Test tracker (even with misleading filename) passes
        valid_tracker = TemporalGraphTracker(compact_mode=True)
        valid_tracker.stage_event(691199.0, "U1@DOM1", "C1", "C2")
        valid_tracker.commit_timestamp_batch(691199.0)
        misleading_path = tmp_path / "test_partition_decoy_name.pt"
        torch.save(valid_tracker.to_state_dict(), misleading_path)

        res = eng.run([_ev(691200, "U1@DOM1", "C1", "C3")], initial_graph_state=misleading_path)
        assert res.metrics.scored_events == 1

        # 3. Test-contaminated tracker (t >= TEST_START_TIME) is rejected even under benign name
        test_tracker = TemporalGraphTracker(compact_mode=True)
        test_tracker.stage_event(1036800.0, "U1@DOM1", "C1", "C2")
        test_tracker.commit_timestamp_batch(1036800.0)
        benign_name_path = tmp_path / "train_end_tracker.pt"
        torch.save(test_tracker.to_state_dict(), benign_name_path)

        with pytest.raises(ValueError, match="Test-period or later"):
            TemporalInferenceEngine.restore_tracker(test_tracker)
        with pytest.raises(ValueError, match="Test-period or later"):
            TemporalInferenceEngine.restore_tracker(benign_name_path)

        post_test_tracker = TemporalGraphTracker(compact_mode=True)
        post_test_tracker.stage_event(1300000.0, "U1@DOM1", "C1", "C2")
        post_test_tracker.commit_timestamp_batch(1300000.0)
        with pytest.raises(ValueError, match="Test-period or later"):
            TemporalInferenceEngine.restore_tracker(post_test_tracker)

        # 4. Tampered scalar watermark hiding Test edge timestamps is caught
        tampered_edge = test_tracker.to_state_dict()
        tampered_edge["last_committed_time"] = 500000.0
        tampered_edge["edge_history"]["max_recorded_time"] = 500000.0
        with pytest.raises(ValueError, match="Test-period or later"):
            TemporalInferenceEngine.restore_tracker(tampered_edge)

        # 5. Tampered scalar hiding Test triple timestamp is caught
        tampered_triple = valid_tracker.to_state_dict()
        key0 = next(iter(tampered_triple["triple_history"]))
        tampered_triple["triple_history"][key0] = 1050000.0
        with pytest.raises(ValueError, match="Test-period or later"):
            TemporalInferenceEngine.restore_tracker(tampered_triple)

        # 6. Missing / unverifiable metadata or non-compact / staged trackers are rejected
        for bad_key in ("last_committed_time", "edge_history", "triple_history"):
            missing_sd = valid_tracker.to_state_dict()
            del missing_sd[bad_key]
            with pytest.raises(ValueError, match="Unverifiable"):
                TemporalInferenceEngine.restore_tracker(missing_sd)

        missing_watermark = valid_tracker.to_state_dict()
        missing_watermark["last_committed_time"] = -1.0
        with pytest.raises(ValueError, match="Unverifiable"):
            TemporalInferenceEngine.restore_tracker(missing_watermark)

        bad_prov = valid_tracker.to_state_dict()
        bad_prov["temporal_provenance"] = {"strict_pre_test": False, "test_start_time": 1036800}
        with pytest.raises(ValueError, match="Unverifiable"):
            TemporalInferenceEngine.restore_tracker(bad_prov)

        staged = TemporalGraphTracker(compact_mode=True)
        staged.stage_event(100.0, "U1@DOM1", "C1", "C2")
        with pytest.raises(ValueError, match="uncommitted staged"):
            TemporalInferenceEngine.restore_tracker(staged)

        non_compact = TemporalGraphTracker(compact_mode=False)
        with pytest.raises(ValueError, match="compact_mode=True"):
            TemporalInferenceEngine.restore_tracker(non_compact)

    def test_raw_input_test_boundary_blocks_logon_and_logoff(self, tmp_path: Path) -> None:
        ckpt_path, _, _, _, _ = _make_synthetic_checkpoint(
            tmp_path, arch="graphsage", schema_version="1.4", with_standardizer=False
        )
        pred = CheckpointPredictor.from_checkpoint(
            ckpt_path, device="cpu", strict_d4_standardizer=False
        )
        eng = TemporalInferenceEngine(pred, batch_size=4, seed=5)

        ev_pre = _ev(100, "U_PRE@DOM1", "C1", "C2", orientation="LogOn")
        ev_test_logon = _ev(1050000, "U_TEST_ON@DOM1", "C3", "C4", orientation="LogOn")
        ev_test_logoff = _ev(1036800, "U_TEST_OFF@DOM1", "C5", "C6", orientation="LogOff")

        # Raw file with Test LogOn and raw file with Test LogOff must raise under max_time=None
        raw_logon = tmp_path / "raw_test_logon.txt"
        raw_logon.write_text(
            "\n".join([_format_lanl_line(ev_pre), _format_lanl_line(ev_test_logon)]) + "\n",
            encoding="utf-8",
        )
        raw_logoff = tmp_path / "raw_test_logoff.txt"
        raw_logoff.write_text(
            "\n".join([_format_lanl_line(ev_pre), _format_lanl_line(ev_test_logoff)]) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Test partition"):
            eng.run(raw_logon)
        with pytest.raises(ValueError, match="Test partition"):
            eng.run(raw_logoff)

        # Iterables (AuthEvent & raw str) with Test LogOff also raise under max_time=None
        with pytest.raises(ValueError, match="Test partition"):
            eng.run([ev_pre, ev_test_logoff])
        with pytest.raises(ValueError, match="Test partition"):
            eng.run([_format_lanl_line(ev_pre), _format_lanl_line(ev_test_logoff)])

        # Bounded window max_time=TEST_START_TIME stops at boundary before Test LogOff/LogOn
        raw_mixed = tmp_path / "raw_mixed_boundary.txt"
        raw_mixed.write_text(
            "\n".join(
                [
                    _format_lanl_line(ev_pre),
                    _format_lanl_line(ev_test_logoff),
                    _format_lanl_line(ev_test_logon),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        res_file = eng.run(raw_mixed, max_time=1036800)
        assert res_file.metrics.scored_events == 1
        assert res_file.metrics.eligible_logon_events == 1
        assert res_file.metrics.skipped_non_logon_events == 0
        assert res_file.metrics.timestamps_committed == 1
        assert res_file.tracker.indexer.lookup_user("U_TEST_OFF@DOM1") is None
        assert res_file.tracker.indexer.lookup_user("U_TEST_ON@DOM1") is None

        res_str_iter = eng.run(
            [
                _format_lanl_line(ev_pre),
                _format_lanl_line(ev_test_logoff),
                _format_lanl_line(ev_test_logon),
            ],
            max_time=1036800,
        )
        assert res_str_iter.metrics.scored_events == 1
        assert res_str_iter.metrics.skipped_non_logon_events == 0
        assert res_str_iter.tracker.indexer.lookup_user("U_TEST_OFF@DOM1") is None
        assert res_str_iter.tracker.indexer.lookup_user("U_TEST_ON@DOM1") is None


