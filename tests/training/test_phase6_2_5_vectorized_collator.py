"""Phase 6.2.5 differential, parity, and edge-case tests for vectorized collator."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
import torch

from graphsentinel.graph.negative_sampler import (
    NegativeBatch,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.sampler import HeteroNeighborSampler
from graphsentinel.graph.schema import NODE_HOST, NODE_USER
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker
from graphsentinel.models.gnn_base import TripartiteEventScoringHead
from graphsentinel.models.graphsage import HeteroGraphSAGE
from graphsentinel.schema.enums import SplitPartition
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.anchors import TrainingAnchor
from graphsentinel.training.collator import (
    TemporalBatchCollator,
    map_global_ids_to_local,
    map_triples_to_local,
)
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline
from graphsentinel.training.validator import VAL_START_TIME, ValidationEvaluator


def _ev(t: float, u: str, s: str, d: str) -> AuthEvent:
    return AuthEvent(
        time=float(t),
        src_user=u,
        dst_user=u,
        src_computer=s,
        dst_computer=d,
        auth_type="Kerberos",
        logon_type="Network",
        orientation="LogOn",
        result="Success",
    )


def _legacy_dict_map_triples(
    user_ids: list[int],
    host_ids: list[int],
    pos_global: torch.Tensor,
    neg_global: torch.Tensor,
    num_negatives: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Phase 6.2.4 Python-dict remapping logic."""
    u_map = {int(gid): i for i, gid in enumerate(user_ids)}
    h_map = {int(gid): i for i, gid in enumerate(host_ids)}
    b = pos_global.size(0)
    pos_loc = torch.tensor(
        [
            [
                u_map[int(pos_global[i, 0])],
                h_map[int(pos_global[i, 1])],
                h_map[int(pos_global[i, 2])],
            ]
            for i in range(b)
        ],
        dtype=torch.long,
    )
    if num_negatives == 1:
        neg_loc = torch.tensor(
            [
                [
                    u_map[int(neg_global[i, 0])],
                    h_map[int(neg_global[i, 1])],
                    h_map[int(neg_global[i, 2])],
                ]
                for i in range(b)
            ],
            dtype=torch.long,
        )
    else:
        neg_loc = torch.tensor(
            [
                [
                    [
                        u_map[int(neg_global[i, k, 0])],
                        h_map[int(neg_global[i, k, 1])],
                        h_map[int(neg_global[i, k, 2])],
                    ]
                    for k in range(num_negatives)
                ]
                for i in range(b)
            ],
            dtype=torch.long,
        )
    return pos_loc, neg_loc


def _build_sampler_subgraph(
    n_events: int = 80, batch_size: int = 16, num_negatives: int = 5
) -> tuple[list[TrainingAnchor], NegativeBatch, Any]:
    tracker = TemporalGraphTracker(compact_mode=True)
    prev_t: float | None = None
    for i in range(n_events):
        t = float(10 + i // 4)
        if prev_t is not None and t != prev_t:
            tracker.commit_timestamp_batch(prev_t)
        tracker.stage_event(t, f"U{i % 10}", f"H{i % 15}", f"H{(i + 3) % 15}")
        prev_t = t
    if prev_t is not None:
        tracker.commit_timestamp_batch(prev_t)
    tracker.edge_history.compact()

    q_t = 200.0
    anchors = [
        TrainingAnchor(
            query_time=q_t,
            user=f"U{i % 10}",
            src_host=f"H{i % 15}",
            dst_host=f"H{(i + 3) % 15}",
            user_id=tracker.indexer.intern_user(f"U{i % 10}"),
            src_host_id=tracker.indexer.intern_host(f"H{i % 15}"),
            dst_host_id=tracker.indexer.intern_host(f"H{(i + 3) % 15}"),
            event_id=f"ev_{i}",
        )
        for i in range(batch_size)
    ]

    pos_t = torch.tensor(
        [[a.user_id, a.src_host_id, a.dst_host_id] for a in anchors], dtype=torch.long
    )
    rng = random.Random(42)
    if num_negatives == 1:
        neg_t = torch.tensor(
            [[a.user_id, a.src_host_id, rng.randrange(15)] for a in anchors], dtype=torch.long
        )
    else:
        neg_t = torch.tensor(
            [
                [[a.user_id, rng.randrange(15), rng.randrange(15)] for _ in range(num_negatives)]
                for a in anchors
            ],
            dtype=torch.long,
        )
    neg_batch = NegativeBatch(
        pos_triples=pos_t,
        neg_triples=neg_t,
        strategy=NegativeSamplingStrategy.UNIFORM,
        num_negatives=num_negatives,
        corruption_modes=["dst_host"] * batch_size,
        pos_indices=torch.arange(batch_size, dtype=torch.long),
    )

    u_seeds = sorted({int(x) for x in pos_t[:, 0]} | {int(x) for x in neg_t[..., 0].reshape(-1)})
    h_seeds = sorted(
        {int(x) for x in pos_t[:, 1:3].reshape(-1)} | {int(x) for x in neg_t[..., 1:3].reshape(-1)}
    )
    sampler = HeteroNeighborSampler(fanout=[15, 10], max_nodes=None, max_edges=None, seed=42)
    sg = sampler.sample_causal_neighborhood(
        None,
        {
            NODE_USER: torch.tensor(u_seeds, dtype=torch.long),
            NODE_HOST: torch.tensor(h_seeds, dtype=torch.long),
        },
        query_time=q_t,
        tracker=tracker,
    )
    return anchors, neg_batch, sg


@pytest.mark.parametrize("num_negatives", [1, 5])
def test_exact_old_new_collator_equality_training(num_negatives: int) -> None:
    """Vectorized collator matches legacy dict mapping bit-for-bit for K=1 and K=5 negatives."""
    anchors, neg_batch, sg = _build_sampler_subgraph(batch_size=32, num_negatives=num_negatives)
    collator = TemporalBatchCollator()
    batch = collator.collate(anchors, neg_batch, sg)

    u_list = sg.subgraph_data[NODE_USER].node_id.tolist()
    h_list = sg.subgraph_data[NODE_HOST].node_id.tolist()
    exp_pos, exp_neg = _legacy_dict_map_triples(
        u_list, h_list, neg_batch.pos_triples, neg_batch.neg_triples, num_negatives
    )

    assert torch.equal(batch.pos_triples, exp_pos)
    assert torch.equal(batch.neg_triples, exp_neg)
    assert torch.equal(batch.pos_global_triples, neg_batch.pos_triples)
    assert torch.equal(batch.neg_global_triples, neg_batch.neg_triples)
    assert [a.event_id for a in batch.anchor_events] == [a.event_id for a in anchors]
    assert batch.corruption_modes == tuple(neg_batch.corruption_modes)


def test_missing_id_rejection_bounds_and_gaps() -> None:
    """Missing IDs (< min, in-gap, > max, empty subgraph) raise ValueError without clamping."""
    sorted_ids = torch.tensor([10, 20, 40, 80], dtype=torch.long)

    # Below min -> searchsorted returns 0 -> caught by equality check
    with pytest.raises(ValueError, match="ID 5 not present"):
        map_global_ids_to_local(sorted_ids, torch.tensor([20, 5]), entity_role="Test user")

    # Between existing IDs -> searchsorted returns 2 -> caught by equality check
    with pytest.raises(ValueError, match="ID 30 not present"):
        map_global_ids_to_local(sorted_ids, torch.tensor([30]), entity_role="Test host")

    # Above max -> searchsorted returns len(sorted_ids) -> caught by bounds check
    with pytest.raises(ValueError, match="ID 99 not present"):
        map_global_ids_to_local(sorted_ids, torch.tensor([80, 99]), entity_role="Test host")

    # Empty subgraph with non-empty queries -> raises explicit ValueError
    with pytest.raises(ValueError, match="not present in empty"):
        map_global_ids_to_local(
            torch.empty(0, dtype=torch.long), torch.tensor([0]), entity_role="Test user"
        )

    # Collator rejects missing ID in positive & negative triples
    anchors, neg_batch, sg = _build_sampler_subgraph(batch_size=4, num_negatives=2)
    collator = TemporalBatchCollator()

    bad_pos = neg_batch.pos_triples.clone()
    bad_pos[2, 2] = 999_999
    with pytest.raises(ValueError, match="999999 not present"):
        collator.collate(
            anchors,
            NegativeBatch(
                pos_triples=bad_pos,
                neg_triples=neg_batch.neg_triples,
                strategy=neg_batch.strategy,
                num_negatives=neg_batch.num_negatives,
                corruption_modes=neg_batch.corruption_modes,
                pos_indices=neg_batch.pos_indices,
            ),
            sg,
        )

    bad_neg = neg_batch.neg_triples.clone()
    bad_neg[1, 1, 0] = 888_888
    with pytest.raises(ValueError, match="888888 not present"):
        collator.collate(
            anchors,
            NegativeBatch(
                pos_triples=neg_batch.pos_triples,
                neg_triples=bad_neg,
                strategy=neg_batch.strategy,
                num_negatives=neg_batch.num_negatives,
                corruption_modes=neg_batch.corruption_modes,
                pos_indices=neg_batch.pos_indices,
            ),
            sg,
        )


def test_user_host_namespace_isolation_on_colliding_integer_ids() -> None:
    """Identical numeric IDs in USER and HOST map strictly within their own node type."""
    user_ids = torch.tensor([0, 5, 42], dtype=torch.long)
    host_ids = torch.tensor([42, 100], dtype=torch.long)

    triples = torch.tensor([[42, 42, 100], [0, 100, 42]], dtype=torch.long)
    local = map_triples_to_local(user_ids, host_ids, triples, role_prefix="Collision")
    assert torch.equal(local, torch.tensor([[2, 0, 1], [0, 1, 0]], dtype=torch.long))

    # ID 100 exists ONLY in HOST, so querying it as USER must fail!
    bad_user_collision = torch.tensor([[100, 42, 42]], dtype=torch.long)
    with pytest.raises(ValueError, match="Collision user ID 100 not present"):
        map_triples_to_local(user_ids, host_ids, bad_user_collision, role_prefix="Collision")


def test_empty_inputs_duplicate_anchors_unsorted_and_large_ids() -> None:
    """Handles empty tensors, duplicate anchors, unsorted triples/subgraphs, and >32-bit IDs."""
    # 1. Empty tensor helper
    empty_q = torch.empty((0, 3), dtype=torch.long)
    res_empty = map_triples_to_local(
        torch.tensor([1, 2], dtype=torch.long),
        torch.tensor([3, 4], dtype=torch.long),
        empty_q,
    )
    assert res_empty.shape == (0, 3) and res_empty.dtype == torch.long

    # 2. Empty collator for K=5
    collator = TemporalBatchCollator()
    _, _, sg = _build_sampler_subgraph(batch_size=2, num_negatives=2)
    empty_nb = NegativeBatch(
        pos_triples=torch.empty((0, 3), dtype=torch.long),
        neg_triples=torch.empty((0, 5, 3), dtype=torch.long),
        strategy=NegativeSamplingStrategy.UNIFORM,
        num_negatives=5,
        corruption_modes=[],
        pos_indices=torch.empty(0, dtype=torch.long),
    )
    eb = collator.collate([], empty_nb, sg)
    assert (
        eb.batch_size == 0 and eb.pos_triples.shape == (0, 3) and eb.neg_triples.shape == (0, 5, 3)
    )

    # 3. Duplicate anchors & unsorted order & unsorted subgraph_node_ids & >32-bit IDs
    big_u = 2_500_000_011
    big_h = 3_100_000_007
    unsorted_u = torch.tensor([big_u, 5, 99], dtype=torch.long)
    unsorted_h = torch.tensor([big_h, 1, 50, 12], dtype=torch.long)
    triples = torch.tensor(
        [
            [big_u, 12, big_h],
            [5, 50, 1],
            [big_u, 12, big_h],  # exact duplicate
            [99, 1, 50],
        ],
        dtype=torch.long,
    )
    loc = map_triples_to_local(unsorted_u, unsorted_h, triples)
    exp = torch.tensor([[0, 3, 0], [1, 2, 1], [0, 3, 0], [2, 1, 2]], dtype=torch.long)
    assert torch.equal(loc, exp)


def test_training_pipeline_parity_and_cold_start_validation_parity(tmp_path: Path) -> None:
    """Pipeline and ValidationEvaluator match legacy metrics & quarantine ground truth."""
    train_events = [
        _ev(float(10 + i // 3), f"U{i % 6}", f"H{i % 8}", f"H{(i + 2) % 8}") for i in range(60)
    ]

    def _run_train(n_events: int) -> list[Any]:
        tracker = TemporalGraphTracker(compact_mode=True)
        cfg = PipelineConfig(
            batch_size=8,
            num_negatives=3,
            fanout=[8, 4],
            compact_tracker=True,
            e_subbatch_target=90_000,
            seed=42,
        )
        pipe = TemporalTrainingDataPipeline(config=cfg, tracker=tracker)
        return list(pipe.stream_batches(train_events[:n_events]))

    batches_a = _run_train(60)
    batches_b = _run_train(60)
    assert len(batches_a) > 0 and len(batches_a) == len(batches_b)
    for ba, bb in zip(batches_a, batches_b, strict=True):
        assert torch.equal(ba.pos_triples, bb.pos_triples)
        assert torch.equal(ba.neg_triples, bb.neg_triples)
        assert [x.event_id for x in ba.anchor_events] == [x.event_id for x in bb.anchor_events]

    # Validation completeness + cold-start + Red Team label quarantine + old/new dict parity
    t_groups: dict[float, list[AuthEvent]] = {}
    for ev in train_events:
        t_groups.setdefault(ev.time, []).append(ev)
    tracker2 = TemporalGraphTracker(compact_mode=True)
    for t_k in sorted(t_groups):
        for ev in t_groups[t_k]:
            tracker2.stage_event(ev.time, ev.src_user, ev.src_computer, ev.dst_computer)
        tracker2.commit_timestamp_batch(t_k)

    val_events = [
        _ev(VAL_START_TIME + 5, "U0", "H0", "H2"),
        _ev(VAL_START_TIME + 5, "COLD_U1", "COLD_H_SRC", "H2"),
        _ev(VAL_START_TIME + 10, "U1", "COLD_H2", "COLD_H_DST"),
        _ev(VAL_START_TIME + 10, "COLD_U2", "COLD_H3", "H1"),
        _ev(VAL_START_TIME + 86405, "U0", "H0", "H2"),  # second validation day + duplicate key test
    ]
    gt_a = {(VAL_START_TIME + 5, "COLD_U1", "COLD_H_SRC", "H2")}
    gt_b = {(VAL_START_TIME + 10, "COLD_U2", "COLD_H3", "H1")}

    torch.manual_seed(42)
    model = HeteroGraphSAGE(hidden_dim=16, num_layers=2, dropout=0.0)
    head = TripartiteEventScoringHead(hidden_dim=16, dropout=0.0)
    evaluator = ValidationEvaluator()

    import copy
    from unittest.mock import patch

    import graphsentinel.training.validator as val_mod

    t_copy_a = TemporalGraphTracker.from_state_dict(copy.deepcopy(tracker2.to_state_dict()))
    t_copy_b = TemporalGraphTracker.from_state_dict(copy.deepcopy(tracker2.to_state_dict()))
    t_copy_dict = TemporalGraphTracker.from_state_dict(copy.deepcopy(tracker2.to_state_dict()))

    res_a = evaluator.evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=val_events,
        tracker=t_copy_a,
        sampler=HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=77),
        ground_truth_keys=gt_a,
        batch_size=3,
        e_subbatch_target=90_000,
        authoritative_partition_positives=1,
        device="cpu",
    )
    res_b = evaluator.evaluate_partition_streaming(
        epoch=1,
        split=SplitPartition.VAL,
        model=model,
        scoring_head=head,
        event_source=val_events,
        tracker=t_copy_b,
        sampler=HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=77),
        ground_truth_keys=gt_b,
        batch_size=3,
        e_subbatch_target=90_000,
        authoritative_partition_positives=1,
        device="cpu",
    )

    def _dict_val_map(
        u_ids: torch.Tensor, h_ids: torch.Tensor, triples: torch.Tensor, role_prefix: str = ""
    ) -> torch.Tensor:
        del role_prefix
        pos_l, _ = _legacy_dict_map_triples(u_ids.tolist(), h_ids.tolist(), triples, triples, 1)
        return pos_l

    with patch.object(val_mod, "map_triples_to_local", side_effect=_dict_val_map):
        res_dict = evaluator.evaluate_partition_streaming(
            epoch=1,
            split=SplitPartition.VAL,
            model=model,
            scoring_head=head,
            event_source=val_events,
            tracker=t_copy_dict,
            sampler=HeteroNeighborSampler(fanout=[6, 4], max_nodes=None, max_edges=None, seed=77),
            ground_truth_keys=gt_a,
            batch_size=3,
            e_subbatch_target=90_000,
            authoritative_partition_positives=1,
            device="cpu",
        )

    assert res_a.total_val_events == 5
    assert res_b.total_val_events == 5
    assert res_dict.total_val_events == 5
    assert res_a.val_loss == pytest.approx(res_dict.val_loss, abs=1e-7)
    assert res_a.val_loss == pytest.approx(res_b.val_loss, abs=1e-7)
    assert res_a.recall_at_50 == res_dict.recall_at_50
    assert res_a.recall_at_100 == res_dict.recall_at_100
    assert res_a.recall_at_500 == res_dict.recall_at_500
    assert res_a.recall_at_1000 == res_dict.recall_at_1000
    assert res_a.mrr == res_dict.mrr
    assert res_a.mean_rank == res_dict.mean_rank
    assert res_a.daily_breakdown == res_dict.daily_breakdown


def test_dtype_and_device_preservation() -> None:
    """Supports int32 queries upgraded cleanly to torch.long and CUDA execution when available."""
    node_ids_u = torch.tensor([10, 20, 30], dtype=torch.long)
    node_ids_h = torch.tensor([100, 200, 300], dtype=torch.long)
    q_int32 = torch.tensor([[30, 200, 100], [10, 300, 200]], dtype=torch.int32)

    out_cpu = map_triples_to_local(node_ids_u, node_ids_h, q_int32)
    assert out_cpu.dtype == torch.long
    assert out_cpu.device.type == "cpu"
    assert torch.equal(out_cpu, torch.tensor([[2, 1, 0], [0, 2, 1]], dtype=torch.long))

    if torch.cuda.is_available():
        q_cuda = q_int32.to("cuda")
        out_cuda = map_triples_to_local(node_ids_u.to("cuda"), node_ids_h.to("cuda"), q_cuda)
        assert out_cuda.dtype == torch.long
        assert out_cuda.device.type == "cuda"
        assert torch.equal(out_cuda.cpu(), out_cpu)

        anchors, neg_batch, sg = _build_sampler_subgraph(batch_size=4, num_negatives=2)
        batch_cuda = TemporalBatchCollator().collate(anchors, neg_batch, sg).to("cuda")
        assert batch_cuda.pos_triples.device.type == "cuda"
        assert batch_cuda.neg_triples.device.type == "cuda"
        assert batch_cuda.pos_global_triples.device.type == "cuda"
        assert batch_cuda.neg_global_triples.device.type == "cuda"
