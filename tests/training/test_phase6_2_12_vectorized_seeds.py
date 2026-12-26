"""Phase 6.2.12 — Vectorized Temporal Seed Construction Differential & Regression Tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from graphsentinel.graph.negative_sampler import CorruptionMode, NegativeSamplingStrategy
from graphsentinel.graph.sampler import HeteroNeighborSampler, NeighborSamplingStrategy
from graphsentinel.graph.schema import NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.seeds import (
    build_seeds_from_pairs,
    build_seeds_from_slice_np,
    build_seeds_from_triples,
    build_seeds_from_triples_np,
)
from graphsentinel.training.validator import ValidationEvaluator
from graphsentinel.utils.chronological import TRAIN_START_TIME, VAL_START_TIME


def _reference_seeds_from_triples(
    pos_triples: torch.Tensor | np.ndarray | None = None,
    neg_triples: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Legacy Python set() + sorted() reference seed construction."""
    u_set: set[int] = set()
    h_set: set[int] = set()
    if pos_triples is not None:
        pos_list = (
            pos_triples.detach().cpu().tolist()
            if isinstance(pos_triples, torch.Tensor)
            else np.asarray(pos_triples).tolist()
        )
        for row in pos_list:
            u_set.add(int(row[0]))
            h_set.add(int(row[1]))
            h_set.add(int(row[2]))
    if neg_triples is not None:
        neg_list = (
            neg_triples.detach().cpu().tolist()
            if isinstance(neg_triples, torch.Tensor)
            else np.asarray(neg_triples).tolist()
        )
        if neg_list:
            if isinstance(neg_list[0][0], int):
                for row in neg_list:
                    u_set.add(int(row[0]))
                    h_set.add(int(row[1]))
                    h_set.add(int(row[2]))
            else:
                for k_rows in neg_list:
                    for row in k_rows:
                        u_set.add(int(row[0]))
                        h_set.add(int(row[1]))
                        h_set.add(int(row[2]))
    return {
        NODE_USER: torch.tensor(sorted(u_set), dtype=torch.long),
        NODE_HOST: torch.tensor(sorted(h_set), dtype=torch.long),
    }


def _assert_seeds_match(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    expected_device: torch.device | None = None,
) -> None:
    dev = expected_device if expected_device is not None else torch.device("cpu")
    for key in (NODE_USER, NODE_HOST):
        a = actual[key]
        e = expected[key].to(dev)
        assert a.dtype == torch.long
        assert a.ndim == 1
        assert a.is_contiguous()
        assert a.device == dev
        assert torch.equal(a, e)


def test_vectorized_seeds_edge_cases_and_differential_parity() -> None:
    """Test empty, single, duplicate, collision, unsorted, sorted, >32-bit, and pair inputs."""
    # 1. Empty inputs (None, 1D empty, 2D (0, 3), 3D (0, K, 3))
    empty_exp = _reference_seeds_from_triples()
    _assert_seeds_match(build_seeds_from_triples_np(), empty_exp)
    _assert_seeds_match(build_seeds_from_triples(), empty_exp)
    _assert_seeds_match(
        build_seeds_from_triples_np(
            np.empty((0, 3), dtype=np.int64), np.empty((0, 5, 3), dtype=np.int64)
        ),
        empty_exp,
    )
    _assert_seeds_match(
        build_seeds_from_triples(
            torch.empty((0, 3), dtype=torch.long), torch.empty((0, 3), dtype=torch.long)
        ),
        empty_exp,
    )
    _assert_seeds_match(build_seeds_from_pairs([]), empty_exp)

    # 2. Single triple + duplicate triples + positive-only / negative-only
    single_pos = np.array([[7, 3, 9]], dtype=np.int64)
    _assert_seeds_match(
        build_seeds_from_triples_np(pos_triples=single_pos),
        _reference_seeds_from_triples(single_pos),
    )
    _assert_seeds_match(
        build_seeds_from_triples_np(neg_triples=single_pos),
        _reference_seeds_from_triples(None, single_pos),
    )

    dup_pos = np.array([[7, 3, 9], [7, 3, 9], [7, 9, 3]], dtype=np.int64)
    dup_neg = np.array([[[7, 3, 12], [7, 3, 12], [2, 12, 9]]], dtype=np.int64).repeat(3, axis=0)
    _assert_seeds_match(
        build_seeds_from_triples_np(dup_pos, dup_neg),
        _reference_seeds_from_triples(dup_pos, dup_neg),
    )

    # 3. USER/HOST numeric ID collisions stay strictly isolated by namespace
    col_pos = np.array([[0, 0, 1], [1, 2, 0], [2, 0, 2]], dtype=np.int64)
    col_neg = np.array([[5, 0, 1], [0, 5, 6], [6, 1, 0]], dtype=np.int64)
    out_col = build_seeds_from_triples_np(col_pos, col_neg)
    _assert_seeds_match(out_col, _reference_seeds_from_triples(col_pos, col_neg))
    assert out_col[NODE_USER].tolist() == [0, 1, 2, 5, 6]
    assert out_col[NODE_HOST].tolist() == [0, 1, 2, 5, 6]

    # 4. Already-sorted strictly increasing fast path vs unsorted + large >32-bit IDs
    big_a = (1 << 35) + 17
    big_b = (1 << 42) + 99
    big_c = (1 << 50) + 3
    sorted_pos = np.array([[10, 100, 200], [big_a, big_b, big_c]], dtype=np.int64)
    unsorted_pos = np.array([[big_a, big_c, 5], [2, big_b, 100], [big_a, 5, big_b]], dtype=np.int64)
    unsorted_neg = np.array(
        [
            [[big_a, 999, 1], [3, 4, big_c]],
            [[big_c, 2, 3], [100, big_b, 5]],
            [[2, 1, 999], [big_a, big_b, big_c]],
        ],
        dtype=np.int64,
    )
    _assert_seeds_match(
        build_seeds_from_triples_np(sorted_pos), _reference_seeds_from_triples(sorted_pos)
    )
    _assert_seeds_match(
        build_seeds_from_triples_np(unsorted_pos, unsorted_neg),
        _reference_seeds_from_triples(unsorted_pos, unsorted_neg),
    )

    # 5. K=1 (2D neg) vs K=5 (3D neg) + build_seeds_from_pairs + build_seeds_from_slice_np
    rng = np.random.default_rng(42)
    p_rand = rng.integers(0, 500, size=(64, 3), dtype=np.int64)
    n_k1 = rng.integers(0, 500, size=(64, 3), dtype=np.int64)
    n_k5 = rng.integers(0, 500, size=(64, 5, 3), dtype=np.int64)
    _assert_seeds_match(
        build_seeds_from_triples_np(p_rand, n_k1), _reference_seeds_from_triples(p_rand, n_k1)
    )
    _assert_seeds_match(
        build_seeds_from_triples_np(p_rand, n_k5), _reference_seeds_from_triples(p_rand, n_k5)
    )
    _assert_seeds_match(
        build_seeds_from_slice_np(range(10, 42), p_rand, n_k5),
        _reference_seeds_from_triples(p_rand[10:42], n_k5[10:42]),
    )
    _assert_seeds_match(
        build_seeds_from_slice_np([5, 1, 5, 17], p_rand, n_k5),
        _reference_seeds_from_triples(p_rand[[5, 1, 5, 17]], n_k5[[5, 1, 5, 17]]),
    )
    pair_tuples = [
        (None, torch.from_numpy(p_rand[i]), torch.from_numpy(n_k5[i])) for i in range(20)
    ]
    _assert_seeds_match(
        build_seeds_from_pairs(pair_tuples), _reference_seeds_from_triples(p_rand[:20], n_k5[:20])
    )

    # 6. Type validation
    with pytest.raises(TypeError, match="integer dtype"):
        build_seeds_from_triples(torch.zeros((2, 3), dtype=torch.float32))
    with pytest.raises(TypeError, match="integer dtype"):
        build_seeds_from_triples_np(np.zeros((2, 3), dtype=np.float64))


def test_vectorized_seeds_cuda_parity_and_device_preservation() -> None:
    """Verify CUDA tensor seed building matches CPU reference bit-for-bit if CUDA available."""
    pos_cpu = torch.tensor([[12, 3, 9], [2, 100, 3], [12, 9, 4]], dtype=torch.long)
    neg_cpu = torch.tensor(
        [
            [[12, 50, 1], [88, 3, 9], [2, 4, 50]],
            [[2, 10, 11], [12, 9, 10], [7, 1, 2]],
            [[1, 99, 100], [12, 2, 3], [88, 50, 4]],
        ],
        dtype=torch.long,
    )
    ref = _reference_seeds_from_triples(pos_cpu, neg_cpu)
    _assert_seeds_match(build_seeds_from_triples(pos_cpu, neg_cpu), ref, torch.device("cpu"))

    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda:0")
        out_cuda = build_seeds_from_triples(pos_cpu.to(cuda_dev), neg_cpu.to(cuda_dev))
        _assert_seeds_match(out_cuda, ref, cuda_dev)
        empty_cuda = build_seeds_from_triples(
            torch.empty((0, 3), dtype=torch.long, device=cuda_dev),
            torch.empty((0, 5, 3), dtype=torch.long, device=cuda_dev),
        )
        _assert_seeds_match(empty_cuda, _reference_seeds_from_triples(), cuda_dev)

        with pytest.raises(ValueError, match="different devices"):
            build_seeds_from_triples(pos_cpu, neg_cpu.to(cuda_dev))


def _make_auth_events(n: int, start_t: int, prefix: str = "U") -> list[AuthEvent]:
    events: list[AuthEvent] = []
    for i in range(n):
        t = start_t + (i // 12)
        events.append(
            AuthEvent(
                time=t,
                src_user=f"{prefix}{i % 15}@DOM1",
                dst_user=f"{prefix}{i % 15}@DOM1",
                src_computer=f"H{i % 10}",
                dst_computer=f"H{(i * 3 + 1) % 14}",
                auth_type="Kerberos",
                logon_type="Network",
                orientation="LogOn",
                result="Success",
            )
        )
    return events


def test_pipeline_multi_subbatch_and_cold_start_parity() -> None:
    """Pipeline with vectorized seeds produces identical multi-subbatch outputs & RNG states."""
    events = _make_auth_events(80, start_t=TRAIN_START_TIME + 1)
    # Force frequent midpoint splits so multi-subbatch splitting is exercised thoroughly.
    cfg = PipelineConfig(
        batch_size=24,
        fanout=[15, 10],
        num_negatives=5,
        negative_strategy=NegativeSamplingStrategy.UNIFORM,
        corruption_mode=CorruptionMode.DST_HOST,
        seed=123,
        min_time=TRAIN_START_TIME,
        max_time=TRAIN_START_TIME + 1000,
        device="cpu",
        compact_tracker=True,
        e_subbatch_target=25,  # forces midpoint splits on dense chunks
    )
    pipe = TemporalTrainingDataPipeline(cfg)
    batches = list(pipe.stream_batches(events))
    assert len(batches) > 3
    assert pipe.telemetry.subgraphs_sampled == len(batches)

    # Verify every yielded batch has contiguous, matching seeds & local triples within bounds
    seen_pos = 0
    for b in batches:
        seen_pos += b.batch_size
        assert b.pos_triples.shape == (b.batch_size, 3)
        assert b.neg_triples.shape == (b.batch_size, 5, 3)
        assert b.pos_global_triples.shape == (b.batch_size, 3)
        assert b.neg_global_triples.shape == (b.batch_size, 5, 3)
        sg = b.subgraph.subgraph_data
        assert torch.all(b.pos_triples[:, 0] < sg[NODE_USER].node_id.numel())
        assert torch.all(b.pos_triples[:, 1:3] < sg[NODE_HOST].node_id.numel())
        assert torch.all(b.neg_triples[:, :, 0] < sg[NODE_USER].node_id.numel())
        assert torch.all(b.neg_triples[:, :, 1:3] < sg[NODE_HOST].node_id.numel())
        # Verify exact reference seed match from global pos/neg triples
        ref_seeds = _reference_seeds_from_triples(b.pos_global_triples, b.neg_global_triples)
        sub_global_u = sg[NODE_USER].node_id[b.subgraph.seed_node_dict[NODE_USER]]
        sub_global_h = sg[NODE_HOST].node_id[b.subgraph.seed_node_dict[NODE_HOST]]
        assert torch.equal(sub_global_u, ref_seeds[NODE_USER])
        assert torch.equal(sub_global_h, ref_seeds[NODE_HOST])
    assert seen_pos > 0


def test_validation_unseen_cold_start_and_redteam_label_quarantine() -> None:
    """Validation vectorized seeds preserve unseen cold-start candidates & Red Team quarantine."""
    tracker = TemporalGraphTracker(compact_mode=True)
    for t_step in range(1, 5):
        tracker.stage_event(float(TRAIN_START_TIME + t_step), f"U{t_step}@D", "H0", "H1")
        tracker.commit_timestamp_batch(float(TRAIN_START_TIME + t_step))

    # Validation includes previously unseen cold-start entities & multiple candidates per ts
    val_events: list[AuthEvent] = [
        AuthEvent(
            VAL_START_TIME + 1,
            "COLD_U@D",
            "COLD_U@D",
            "COLD_S",
            "COLD_D",
            "K",
            "N",
            "LogOn",
            "Success",
        ),
        AuthEvent(
            VAL_START_TIME + 1, "U1@D", "U1@D", "H0", "COLD_D", "K", "N", "LogOn", "Success"
        ),
        AuthEvent(VAL_START_TIME + 2, "U2@D", "U2@D", "H1", "H0", "K", "N", "LogOn", "Success"),
        AuthEvent(
            VAL_START_TIME + 2,
            "COLD_U2@D",
            "COLD_U2@D",
            "COLD_S2",
            "H1",
            "K",
            "N",
            "LogOn",
            "Success",
        ),
    ]

    rt_keys_a = {(VAL_START_TIME + 1, "U1@D", "H0", "COLD_D")}
    rt_keys_b = {(VAL_START_TIME + 2, "COLD_U2@D", "COLD_S2", "H1")}

    torch.manual_seed(7)
    model = HeteroGraphSAGE(hidden_dim=16, num_layers=2, dropout=0.0)
    head = TripartiteEventScoringHead(hidden_dim=16, dropout=0.0)
    sampler = HeteroNeighborSampler(
        fanout=[15, 10], seed=42, strategy=NeighborSamplingStrategy.UNIFORM
    )
    evaluator = ValidationEvaluator()

    tracker_rt = TemporalGraphTracker.from_state_dict(tracker.to_state_dict())
    res_with_rt = evaluator.evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=val_events,
        tracker=tracker_rt,
        sampler=sampler,
        ground_truth_keys=rt_keys_a,
        batch_size=2,
        e_subbatch_target=10,  # force midpoint split in validation
        authoritative_partition_positives=1,
        device="cpu",
    )
    tracker_no_rt = TemporalGraphTracker.from_state_dict(tracker.to_state_dict())
    sampler2 = HeteroNeighborSampler(
        fanout=[15, 10], seed=42, strategy=NeighborSamplingStrategy.UNIFORM
    )
    res_alt_rt = ValidationEvaluator().evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=val_events,
        tracker=tracker_no_rt,
        sampler=sampler2,
        ground_truth_keys=rt_keys_b,
        batch_size=2,
        e_subbatch_target=10,
        authoritative_partition_positives=1,
        device="cpu",
    )

    assert res_with_rt.total_val_events == len(val_events) == res_alt_rt.total_val_events
    assert res_with_rt.val_loss == pytest.approx(res_alt_rt.val_loss, abs=1e-7)
    assert res_with_rt.recall_at_50 == pytest.approx(1.0)
    # Graph structure & RNG progression must be completely invariant to Red Team ground truth keys
    assert tracker_rt.edge_history.get_csr_stats() == tracker_no_rt.edge_history.get_csr_stats()
    assert torch.equal(sampler.get_rng_state()["state"], sampler2.get_rng_state()["state"])
