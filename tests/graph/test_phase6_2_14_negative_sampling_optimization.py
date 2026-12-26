"""Phase 6.2.14 differential, statistical, and checkpoint-safety tests for NegativeSampler."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeBatch,
    NegativeSampler,
    NegativeSamplerMetrics,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.rng_state import (
    BATCHED_NEG_BACKEND,
    CPP_CSR_BACKEND,
    RNG_STATE_SCHEMA_VERSION,
    SPLITMIX64_ALGORITHM,
    TORCH_BATCHED_NEG_ALGORITHM,
    TORCH_GENERATOR_ALGORITHM,
    TORCH_LEGACY_BACKEND,
)
from graphsentinel.graph.temporal_tracker import (
    _TRIPLE_NODE_LIMIT,
    TemporalGraphTracker,
    validate_finite_timestamp,
)
from graphsentinel.schema.events import AuthEvent
from graphsentinel.training.checkpoint import CheckpointManager
from graphsentinel.training.engine import GNNTrainingEngine, TrainingConfig
from graphsentinel.training.pipeline import PipelineConfig, TemporalTrainingDataPipeline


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


def _reference_sample_negatives_for_batch(
    tracker: TemporalGraphTracker,
    generator: torch.Generator,
    pos_triples: list[tuple[int, int, int]] | torch.Tensor,
    query_time: float,
    strategy: NegativeSamplingStrategy = NegativeSamplingStrategy.UNIFORM,
    num_negatives: int = 1,
    corrupt_entity: CorruptionMode = CorruptionMode.DST_HOST,
    mixed_branches: tuple[CorruptionMode, CorruptionMode] = (
        CorruptionMode.DST_HOST,
        CorruptionMode.SRC_HOST,
    ),
    degree_power: float = 0.75,
    max_collision_retries: int = 5,
) -> tuple[NegativeBatch, NegativeSamplerMetrics]:
    """Unmodified Phase 6.2.13 reference scalar NegativeSampler implementation."""
    valid_t = validate_finite_timestamp(query_time)
    metrics = NegativeSamplerMetrics()
    parsed: list[tuple[int, int, int]] = []
    if isinstance(pos_triples, torch.Tensor):
        for row in pos_triples:
            parsed.append((int(row[0]), int(row[1]), int(row[2])))
    else:
        parsed = [(int(u), int(s), int(d)) for u, s, d in pos_triples]

    if not parsed:
        empty_neg = (
            torch.empty((0, 3), dtype=torch.long)
            if num_negatives == 1
            else torch.empty((0, num_negatives, 3), dtype=torch.long)
        )
        return (
            NegativeBatch(
                pos_triples=torch.empty((0, 3), dtype=torch.long),
                neg_triples=empty_neg,
                strategy=strategy,
                num_negatives=num_negatives,
                corruption_modes=[],
                pos_indices=torch.empty(0, dtype=torch.long),
            ),
            metrics,
        )

    if getattr(tracker, "compact_mode", False):
        (
            users_list,
            users_set,
            dst_hosts_list,
            dst_hosts_set,
            src_hosts_list,
            src_hosts_set,
            r3_in_degrees,
        ) = tracker.get_cached_active_universes(valid_t)
    else:
        ref_sampler = NegativeSampler(tracker, degree_power=degree_power)
        (
            users_list,
            users_set,
            dst_hosts_list,
            dst_hosts_set,
            src_hosts_list,
            src_hosts_set,
            r3_in_degrees,
        ) = ref_sampler._get_active_entity_universes(valid_t)

    deg_cache_key: tuple[int, int, float] | None = None
    deg_cache_weights: torch.Tensor | None = None

    def _ref_draw(
        cands: list[int],
        strat: NegativeSamplingStrategy,
        w_dict: dict[int, int] | None = None,
    ) -> int:
        nonlocal deg_cache_key, deg_cache_weights
        n_c = len(cands)
        if strat == NegativeSamplingStrategy.UNIFORM or w_dict is None:
            idx = torch.randint(0, n_c, (1,), generator=generator).item()
            return cands[idx]
        key = (int(tracker.committed_generation), n_c, float(degree_power))
        if deg_cache_key == key and deg_cache_weights is not None:
            wt = deg_cache_weights
        else:
            wt = torch.tensor(
                [max(1.0, float(w_dict.get(h, 0))) ** degree_power for h in cands],
                dtype=torch.float32,
            )
            deg_cache_key = key
            deg_cache_weights = wt
        idx = torch.multinomial(wt, num_samples=1, generator=generator).item()
        return cands[idx]

    accepted_pos: list[tuple[int, int, int]] = []
    accepted_neg: list[Any] = []
    accepted_modes: list[str] = []
    accepted_indices: list[int] = []
    branch_a, branch_b = mixed_branches

    for event_idx, (u, s, d) in enumerate(parsed):
        if corrupt_entity == CorruptionMode.MIXED:
            draw = torch.randint(0, 2, (1,), generator=generator).item()
            mode = branch_a if draw == 0 else branch_b
        else:
            mode = corrupt_entity

        if mode == CorruptionMode.DST_HOST:
            metrics.attempted_dst_corruptions += 1
            if u not in users_set:
                metrics.skipped_cold_start_dst_due_to_user += 1
                continue
            if (s not in src_hosts_set and s not in dst_hosts_set) or not dst_hosts_list:
                metrics.skipped_cold_start_dst_due_to_src_host += 1
                continue
        elif mode == CorruptionMode.SRC_HOST:
            metrics.attempted_src_corruptions += 1
            if u not in users_set:
                metrics.skipped_cold_start_src_due_to_user += 1
                continue
            if (d not in dst_hosts_set and d not in src_hosts_set) or not src_hosts_list:
                metrics.skipped_cold_start_src_due_to_dst_host += 1
                continue
        else:
            metrics.attempted_user_corruptions += 1
            if s not in src_hosts_set and s not in dst_hosts_set:
                metrics.skipped_cold_start_user_due_to_src_host += 1
                continue
            if (d not in dst_hosts_set and d not in src_hosts_set) or not users_list:
                metrics.skipped_cold_start_user_due_to_dst_host += 1
                continue

        event_negatives: list[tuple[int, int, int]] = []
        event_failed = False
        for _ in range(num_negatives):
            sampled_neg: tuple[int, int, int] | None = None
            for _retry in range(max_collision_retries):
                if mode == CorruptionMode.DST_HOST:
                    cand_triple = (u, s, _ref_draw(dst_hosts_list, strategy, r3_in_degrees))
                elif mode == CorruptionMode.SRC_HOST:
                    cand_triple = (
                        u,
                        _ref_draw(src_hosts_list, NegativeSamplingStrategy.UNIFORM),
                        d,
                    )
                else:
                    cand_triple = (
                        _ref_draw(users_list, NegativeSamplingStrategy.UNIFORM),
                        s,
                        d,
                    )
                is_pos_col = (cand_triple == (u, s, d)) or (cand_triple in event_negatives)
                is_hist_col = tracker.is_historical_triple(
                    cand_triple[0], cand_triple[1], cand_triple[2], valid_t
                )
                if is_pos_col or is_hist_col:
                    metrics.triple_collision_retries += 1
                else:
                    sampled_neg = cand_triple
                    break
            if sampled_neg is None:
                metrics.exhaustion_dropped_negatives += 1
                event_failed = True
                break
            event_negatives.append(sampled_neg)

        if event_failed:
            continue

        if mode == CorruptionMode.DST_HOST:
            metrics.accepted_dst_corruptions += 1
        elif mode == CorruptionMode.SRC_HOST:
            metrics.accepted_src_corruptions += 1
        else:
            metrics.accepted_user_corruptions += 1

        if strategy == NegativeSamplingStrategy.UNIFORM:
            metrics.uniform_negatives_generated += len(event_negatives)
        else:
            metrics.degree_aware_negatives_generated += len(event_negatives)

        accepted_pos.append((u, s, d))
        accepted_neg.append(event_negatives[0] if num_negatives == 1 else event_negatives)
        accepted_modes.append(mode.value)
        accepted_indices.append(event_idx)

    pos_t = (
        torch.tensor(accepted_pos, dtype=torch.long)
        if accepted_pos
        else torch.empty((0, 3), dtype=torch.long)
    )
    if not accepted_neg:
        neg_t = (
            torch.empty((0, 3), dtype=torch.long)
            if num_negatives == 1
            else torch.empty((0, num_negatives, 3), dtype=torch.long)
        )
    else:
        neg_t = torch.tensor(accepted_neg, dtype=torch.long)
    idx_t = (
        torch.tensor(accepted_indices, dtype=torch.long)
        if accepted_indices
        else torch.empty(0, dtype=torch.long)
    )
    return (
        NegativeBatch(
            pos_triples=pos_t,
            neg_triples=neg_t,
            strategy=strategy,
            num_negatives=num_negatives,
            corruption_modes=accepted_modes,
            pos_indices=idx_t,
        ),
        metrics,
    )


def _build_tracker(
    *,
    num_users: int = 8,
    num_src: int = 6,
    num_dst: int = 12,
    compact_mode: bool = True,
    dense: bool = False,
) -> tuple[TemporalGraphTracker, list[tuple[int, int, int]]]:
    """Create a multi-timestamp committed graph tracker plus positive test triples."""
    tracker = TemporalGraphTracker(compact_mode=compact_mode)
    users = [tracker.indexer.intern_user(f"U{i}") for i in range(num_users)]
    srcs = [tracker.indexer.intern_host(f"S{i}") for i in range(num_src)]
    dsts = [tracker.indexer.intern_host(f"D{i}") for i in range(num_dst)]

    for t_step in range(1, 5):
        t = float(t_step * 10)
        for u_i, u in enumerate(users):
            n_links = num_dst if dense else 2
            for k in range(n_links):
                s = srcs[(u_i + t_step + k) % num_src]
                d = dsts[(u_i * 3 + k + t_step) % num_dst]
                tracker.stage_event(
                    t,
                    tracker.indexer.get_user_name(u),
                    tracker.indexer.get_host_name(s),
                    tracker.indexer.get_host_name(d),
                )
        tracker.commit_timestamp_batch(t)

    triples = [
        (users[i % num_users], srcs[(i * 3) % num_src], dsts[(i * 5) % num_dst])
        for i in range(40)
    ]
    return tracker, triples


def _assert_legacy_bit_exact(
    sampler: NegativeSampler,
    ref_gen: torch.Generator,
    ref_batch: NegativeBatch,
    ref_metrics: NegativeSamplerMetrics,
    opt_batch: NegativeBatch,
) -> None:
    """Assert exact bit-for-bit equality between Tier 1 and unmodified legacy reference."""
    assert torch.equal(opt_batch.pos_triples, ref_batch.pos_triples)
    assert torch.equal(opt_batch.neg_triples, ref_batch.neg_triples)
    assert torch.equal(opt_batch.pos_indices, ref_batch.pos_indices)
    assert opt_batch.neg_triples.dtype == ref_batch.neg_triples.dtype == torch.long
    assert opt_batch.neg_triples.device == ref_batch.neg_triples.device
    assert opt_batch.pos_triples.shape == ref_batch.pos_triples.shape
    assert opt_batch.neg_triples.shape == ref_batch.neg_triples.shape
    assert opt_batch.corruption_modes == ref_batch.corruption_modes
    assert sampler.metrics == ref_metrics
    assert torch.equal(sampler._generator.get_state(), ref_gen.get_state())

    # Subsequent random draws after sampling must match bit-for-bit
    post_opt = torch.randint(0, 1_000_000, (32,), generator=sampler._generator)
    post_ref = torch.randint(0, 1_000_000, (32,), generator=ref_gen)
    assert torch.equal(post_opt, post_ref)


@pytest.mark.parametrize("compact_mode", [True, False])
@pytest.mark.parametrize(
    "strategy", [NegativeSamplingStrategy.UNIFORM, NegativeSamplingStrategy.DEGREE_AWARE]
)
@pytest.mark.parametrize(
    "corrupt_entity",
    [
        CorruptionMode.DST_HOST,
        CorruptionMode.SRC_HOST,
        CorruptionMode.USER,
        CorruptionMode.MIXED,
    ],
)
@pytest.mark.parametrize("num_negatives", [1, 5])
def test_tier1_legacy_bit_exact_differential_parity(
    compact_mode: bool,
    strategy: NegativeSamplingStrategy,
    corrupt_entity: CorruptionMode,
    num_negatives: int,
) -> None:
    """Verify Tier 1 matches legacy output, telemetry, generator state, and subsequent draws."""
    tracker, triples = _build_tracker(
        num_users=8, num_src=6, num_dst=14, compact_mode=compact_mode
    )
    # Include cold-start entities, duplicates, and repeated triples
    u_cold = tracker.indexer.intern_user("U_COLD")
    s_cold = tracker.indexer.intern_host("S_COLD")
    d_cold = tracker.indexer.intern_host("D_COLD")
    mixed_triples = triples[:12] + [
        (u_cold, triples[0][1], triples[0][2]),
        (triples[1][0], s_cold, triples[1][2]),
        (triples[2][0], triples[2][1], d_cold),
        triples[0],  # duplicate anchor
        triples[0],
    ]

    seed = 2026
    sampler = NegativeSampler(
        tracker,
        degree_power=0.75,
        max_collision_retries=5,
        seed=seed,
        rng_backend=TORCH_LEGACY_BACKEND,
        rng_algorithm=TORCH_GENERATOR_ALGORITHM,
    )
    ref_gen = torch.Generator(device="cpu").manual_seed(seed)

    opt_batch = sampler.sample_negatives_for_batch(
        mixed_triples,
        query_time=100.0,
        strategy=strategy,
        num_negatives=num_negatives,
        corrupt_entity=corrupt_entity,
        mixed_branches=(CorruptionMode.DST_HOST, CorruptionMode.USER),
    )
    ref_batch, ref_metrics = _reference_sample_negatives_for_batch(
        tracker,
        ref_gen,
        mixed_triples,
        query_time=100.0,
        strategy=strategy,
        num_negatives=num_negatives,
        corrupt_entity=corrupt_entity,
        mixed_branches=(CorruptionMode.DST_HOST, CorruptionMode.USER),
    )
    _assert_legacy_bit_exact(sampler, ref_gen, ref_batch, ref_metrics, opt_batch)


@pytest.mark.parametrize("backend", [TORCH_LEGACY_BACKEND, BATCHED_NEG_BACKEND])
def test_empty_single_dense_high_collision_and_exhaustion_edges(backend: str) -> None:
    """Cover empty, single, dense/high-collision, exhaustion, duplicate inputs, and >20-bit IDs."""
    algo = (
        TORCH_GENERATOR_ALGORITHM
        if backend == TORCH_LEGACY_BACKEND
        else TORCH_BATCHED_NEG_ALGORITHM
    )
    tracker, triples = _build_tracker(num_users=5, num_src=4, num_dst=6, dense=True)
    sampler = NegativeSampler(
        tracker,
        max_collision_retries=5,
        seed=99,
        rng_backend=backend,
        rng_algorithm=algo,
    )

    # 1. Empty list and empty tensor
    empty_l = sampler.sample_negatives_for_batch([], query_time=100.0, num_negatives=5)
    assert empty_l.pos_triples.shape == (0, 3)
    assert empty_l.neg_triples.shape == (0, 5, 3)
    empty_t = sampler.sample_negatives_for_batch(
        torch.empty((0, 3), dtype=torch.int32), query_time=100.0, num_negatives=1
    )
    assert empty_t.pos_triples.shape == (0, 3)
    assert empty_t.neg_triples.shape == (0, 3)

    # 2. Single-anchor tensor input (int32 dtype) & legacy check
    single_tensor = torch.tensor([triples[0]], dtype=torch.int32)
    single_out = sampler.sample_negatives_for_batch(
        single_tensor, query_time=100.0, num_negatives=3
    )
    assert single_out.pos_triples.dtype == torch.long
    assert single_out.neg_triples.dtype == torch.long
    assert single_out.pos_triples.shape == (1, 3)
    assert single_out.neg_triples.shape == (1, 3, 3)

    # 3. Exhausted universe: every possible destination already observed historically for (u0, s0)
    exhaust_tracker = TemporalGraphTracker(compact_mode=True)
    u0_name, s0_name = "U_EXH", "S_EXH"
    for idx in range(4):
        exhaust_tracker.stage_event(10.0, u0_name, s0_name, f"D_EXH_{idx}")
    exhaust_tracker.commit_timestamp_batch(10.0)
    u0 = exhaust_tracker.indexer.lookup_user(u0_name)
    s0 = exhaust_tracker.indexer.lookup_host(s0_name)
    d0 = exhaust_tracker.indexer.lookup_host("D_EXH_0")

    exh_sampler = NegativeSampler(
        exhaust_tracker, max_collision_retries=5, seed=7, rng_backend=backend, rng_algorithm=algo
    )
    exh_batch = exh_sampler.sample_negatives_for_batch(
        [(u0, s0, d0)], query_time=20.0, num_negatives=1
    )
    assert exh_batch.pos_triples.size(0) == 0
    assert exh_sampler.metrics.exhaustion_dropped_negatives == 1

    # 4. Large entity IDs > _TRIPLE_NODE_LIMIT (20-bit pack overflow fallback)
    big_tracker = TemporalGraphTracker(compact_mode=True)
    big_u = _TRIPLE_NODE_LIMIT + 10
    big_s = _TRIPLE_NODE_LIMIT + 20
    big_d1 = _TRIPLE_NODE_LIMIT + 30
    big_d2 = _TRIPLE_NODE_LIMIT + 31
    big_tracker._triple_history[(big_u, big_s, big_d1)] = 5.0
    big_tracker._active_users_sorted = [big_u]
    big_tracker._active_users_set = {big_u}
    big_tracker._active_src_hosts_sorted = [big_s]
    big_tracker._active_src_hosts_set = {big_s}
    big_tracker._active_dst_hosts_sorted = [big_d1, big_d2]
    big_tracker._active_dst_hosts_set = {big_d1, big_d2}
    big_tracker._last_committed_time = 5.0

    big_sampler = NegativeSampler(
        big_tracker, max_collision_retries=10, seed=11, rng_backend=backend, rng_algorithm=algo
    )
    big_batch = big_sampler.sample_negatives_for_batch(
        [(big_u, big_s, big_d1)], query_time=10.0, num_negatives=1
    )
    assert big_batch.pos_triples.size(0) == 1
    assert tuple(big_batch.neg_triples[0].tolist()) == (big_u, big_s, big_d2)

    if backend == TORCH_LEGACY_BACKEND:
        ref_gen = torch.Generator(device="cpu").manual_seed(11)
        ref_out, ref_m = _reference_sample_negatives_for_batch(
            big_tracker,
            ref_gen,
            [(big_u, big_s, big_d1)],
            query_time=10.0,
            num_negatives=1,
            max_collision_retries=10,
        )
        _assert_legacy_bit_exact(big_sampler, ref_gen, ref_out, ref_m, big_batch)


@pytest.mark.parametrize("backend", [TORCH_LEGACY_BACKEND, BATCHED_NEG_BACKEND])
def test_validity_no_duplicates_no_history_and_large_batch_determinism(backend: str) -> None:
    """Verify strict positive/historical/duplicate exclusion on large 256-anchor batch."""
    algo = (
        TORCH_GENERATOR_ALGORITHM
        if backend == TORCH_LEGACY_BACKEND
        else TORCH_BATCHED_NEG_ALGORITHM
    )
    tracker, _ = _build_tracker(num_users=25, num_src=20, num_dst=60, dense=False)
    users = tracker._active_users_sorted
    srcs = tracker._active_src_hosts_sorted
    dsts = tracker._active_dst_hosts_sorted

    batch_in = [
        (users[i % len(users)], srcs[(i * 7) % len(srcs)], dsts[(i * 11) % len(dsts)])
        for i in range(256)
    ]
    # Add cold-start anchors at middle & end to verify order preservation
    u_cold = tracker.indexer.intern_user("U_MID_COLD")
    batch_in[100] = (u_cold, srcs[0], dsts[0])

    s1 = NegativeSampler(tracker, seed=555, rng_backend=backend, rng_algorithm=algo)
    s2 = NegativeSampler(tracker, seed=555, rng_backend=backend, rng_algorithm=algo)
    out1 = s1.sample_negatives_for_batch(
        batch_in,
        query_time=100.0,
        strategy=NegativeSamplingStrategy.DEGREE_AWARE,
        num_negatives=5,
        corrupt_entity=CorruptionMode.MIXED,
    )
    out2 = s2.sample_negatives_for_batch(
        batch_in,
        query_time=100.0,
        strategy=NegativeSamplingStrategy.DEGREE_AWARE,
        num_negatives=5,
        corrupt_entity=CorruptionMode.MIXED,
    )
    assert torch.equal(out1.pos_triples, out2.pos_triples)
    assert torch.equal(out1.neg_triples, out2.neg_triples)
    assert torch.equal(out1.pos_indices, out2.pos_indices)
    assert out1.corruption_modes == out2.corruption_modes

    # Cold start event 100 was skipped without altering index order
    idx_list = out1.pos_indices.tolist()
    assert 100 not in idx_list
    assert idx_list == sorted(idx_list)

    for b_idx in range(out1.pos_triples.size(0)):
        pos_t = tuple(out1.pos_triples[b_idx].tolist())
        negs = [tuple(row.tolist()) for row in out1.neg_triples[b_idx]]
        assert len(set(negs)) == 5
        for nt in negs:
            assert nt != pos_t
            assert not tracker.is_historical_triple(nt[0], nt[1], nt[2], 100.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for device test")
@pytest.mark.parametrize("backend", [TORCH_LEGACY_BACKEND, BATCHED_NEG_BACKEND])
def test_cuda_input_tensors_and_pipeline_device_execution(backend: str) -> None:
    """Verify CUDA pos_triples handling and end-to-end CUDA pipeline execution."""
    algo = (
        TORCH_GENERATOR_ALGORITHM
        if backend == TORCH_LEGACY_BACKEND
        else TORCH_BATCHED_NEG_ALGORITHM
    )
    tracker, triples = _build_tracker(num_users=6, num_src=4, num_dst=10)
    pos_cpu = torch.tensor(triples[:16], dtype=torch.long)
    pos_cuda = pos_cpu.to("cuda")

    s_cpu = NegativeSampler(tracker, seed=123, rng_backend=backend, rng_algorithm=algo)
    s_cuda = NegativeSampler(tracker, seed=123, rng_backend=backend, rng_algorithm=algo)

    out_cpu = s_cpu.sample_negatives_for_batch(pos_cpu, query_time=100.0, num_negatives=5)
    out_cuda = s_cuda.sample_negatives_for_batch(pos_cuda, query_time=100.0, num_negatives=5)

    assert torch.equal(out_cpu.pos_triples, out_cuda.pos_triples)
    assert torch.equal(out_cpu.neg_triples, out_cuda.neg_triples)
    assert torch.equal(out_cpu.pos_indices, out_cuda.pos_indices)
    assert out_cuda.neg_triples.device.type == "cpu"
    assert out_cuda.neg_triples.dtype == torch.long

    # End-to-end pipeline producing CUDA batches
    events = [
        _ev(t * 10, f"U{i % 5}", f"S{i % 3}", f"D{(i + t) % 8}")
        for t in range(1, 5)
        for i in range(10)
    ]
    cfg = PipelineConfig(
        batch_size=16,
        num_negatives=5,
        device="cuda",
        seed=42,
        neg_rng_backend=backend,
        neg_rng_algorithm=algo,
    )
    pipeline = TemporalTrainingDataPipeline(cfg)
    batches = list(pipeline.stream_batches(events))
    assert len(batches) >= 2
    for b in batches:
        assert b.pos_triples.device.type == "cuda"
        assert b.neg_triples.device.type == "cuda"
        assert b.neg_triples.dtype == torch.long


def test_batched_neg_v1_statistical_distribution_uniform_and_degree_aware() -> None:
    """Chi-square goodness-of-fit test proving unbiased Uniform and Degree-Aware distributions."""
    tracker = TemporalGraphTracker(compact_mode=True)
    u0 = tracker.indexer.intern_user("U0")
    s0 = tracker.indexer.intern_host("S0")
    dst_names = [f"D{i}" for i in range(10)]
    dst_ids = [tracker.indexer.intern_host(name) for name in dst_names]
    src_names = [f"S{i}" for i in range(8)]
    for sn in src_names:
        tracker.indexer.intern_host(sn)

    # Commit all D0..D9 in active history while D1 is historical for (u0, s0)
    for d_name in dst_names:
        tracker.stage_event(10.0, "U3", "S7", d_name)
    tracker.stage_event(10.0, "U0", "S0", "D1")
    for s_idx in range(1, 7):
        tracker.stage_event(10.0, "U1", f"S{s_idx}", "D2")
        tracker.stage_event(10.0, "U1", f"S{s_idx}", "D3")
    # Extra edges to D5..D9 for non-uniform degree weights
    for d_idx in range(5, 10):
        tracker.stage_event(10.0, "U2", "S2", f"D{d_idx}")
        tracker.stage_event(10.0, "U2", "S3", f"D{d_idx}")
        tracker.stage_event(10.0, "U2", "S4", f"D{d_idx}")
    tracker.commit_timestamp_batch(10.0)

    d0 = dst_ids[0]
    d1 = dst_ids[1]
    id_to_slot = {did: idx for idx, did in enumerate(dst_ids)}
    valid_slots = [idx for idx, did in enumerate(dst_ids) if did not in (d0, d1)]
    valid_dst_set = {dst_ids[idx] for idx in valid_slots}

    # 1. Uniform chi-square over 30,000 samples (K=3 -> 90,000 draws; inclusion prob symmetric)
    uni_sampler = NegativeSampler(
        tracker,
        max_collision_retries=15,
        seed=777,
        rng_backend=BATCHED_NEG_BACKEND,
        rng_algorithm=TORCH_BATCHED_NEG_ALGORITHM,
    )
    pos_uni = [(u0, s0, d0)] * 1000
    counts_uni = np.zeros(len(dst_ids), dtype=np.int64)
    for _ in range(30):
        b = uni_sampler.sample_negatives_for_batch(
            pos_uni, query_time=20.0, strategy=NegativeSamplingStrategy.UNIFORM, num_negatives=3
        )
        assert b.pos_triples.size(0) == 1000
        neg_d = b.neg_triples[:, :, 2].reshape(-1).tolist()
        for did in neg_d:
            assert did in valid_dst_set
            counts_uni[id_to_slot[did]] += 1

    valid_counts = counts_uni[valid_slots]
    total_uni = int(valid_counts.sum())
    expected_uni = total_uni / len(valid_slots)
    chi2_uni = float(((valid_counts - expected_uni) ** 2 / expected_uni).sum())
    # df = 7, chi2_0.999(7) = 24.322 -> require chi2 < 24.32
    assert chi2_uni < 24.32, f"Uniform chi2={chi2_uni:.2f} too high; counts={valid_counts.tolist()}"

    # 2. Degree-aware (K=1 so rejection-conditioned weights equal w_i / sum_{valid} w)
    deg_sampler = NegativeSampler(
        tracker,
        degree_power=0.75,
        max_collision_retries=15,
        seed=888,
        rng_backend=BATCHED_NEG_BACKEND,
        rng_algorithm=TORCH_BATCHED_NEG_ALGORITHM,
    )
    counts_deg = np.zeros(len(dst_ids), dtype=np.int64)
    for _ in range(40):
        b = deg_sampler.sample_negatives_for_batch(
            pos_uni,
            query_time=20.0,
            strategy=NegativeSamplingStrategy.DEGREE_AWARE,
            num_negatives=1,
        )
        assert b.pos_triples.size(0) == 1000
        for did in b.neg_triples[:, 2].tolist():
            assert did in valid_dst_set
            counts_deg[id_to_slot[did]] += 1

    r3_in = tracker._r3_in_degrees_map
    raw_weights = np.array(
        [max(1.0, float(r3_in.get(dst_ids[idx], 0))) ** 0.75 for idx in valid_slots],
        dtype=np.float64,
    )
    probs = raw_weights / raw_weights.sum()
    obs_deg = counts_deg[valid_slots]
    exp_deg = float(obs_deg.sum()) * probs
    chi2_deg = float(((obs_deg - exp_deg) ** 2 / exp_deg).sum())
    assert chi2_deg < 24.32, (
        f"Degree-aware chi2={chi2_deg:.2f} too high; "
        f"obs={obs_deg.tolist()}, exp={exp_deg.tolist()}"
    )


@pytest.mark.parametrize(
    ("backend", "algo"),
    [
        (TORCH_LEGACY_BACKEND, TORCH_GENERATOR_ALGORITHM),
        (BATCHED_NEG_BACKEND, TORCH_BATCHED_NEG_ALGORITHM),
    ],
)
def test_checkpoint_save_resume_and_cross_backend_rejection(
    tmp_path: Path, backend: str, algo: str
) -> None:
    """Verify v1.4 RNG checkpoint save/resume continuation and strict cross-backend rejection."""
    tracker, triples = _build_tracker(num_users=8, num_src=6, num_dst=16)

    sampler_a = NegativeSampler(tracker, seed=31415, rng_backend=backend, rng_algorithm=algo)
    # Advance RNG state with 1 mixed batch
    _ = sampler_a.sample_negatives_for_batch(
        triples[:16],
        query_time=100.0,
        num_negatives=5,
        corrupt_entity=CorruptionMode.MIXED,
    )
    saved_state = sampler_a.get_rng_state()
    assert saved_state["schema_version"] == RNG_STATE_SCHEMA_VERSION
    assert saved_state["backend"] == backend
    assert saved_state["rng_algorithm"] == algo

    expected_next = sampler_a.sample_negatives_for_batch(
        triples[16:32],
        query_time=100.0,
        num_negatives=5,
        corrupt_entity=CorruptionMode.MIXED,
    )

    # Full engine/CheckpointManager v1.4 persistence round-trip
    cfg = TrainingConfig(
        model_type="graphsage",
        hidden_dim=16,
        num_layers=2,
        num_epochs=1,
        batch_size=16,
        total_optimizer_steps=20,
        device="cpu",
        seed=42,
        checkpoint_dir=str(tmp_path / f"ckpt_{backend}"),
        log_dir=str(tmp_path / f"logs_{backend}"),
    )
    restored_sampler = NegativeSampler(tracker, seed=999, rng_backend=backend, rng_algorithm=algo)
    engine = GNNTrainingEngine(cfg, total_steps=20, neg_sampler=restored_sampler)
    restored_sampler.set_rng_state(saved_state)
    ckpt_mgr = CheckpointManager(cfg.checkpoint_dir)
    ckpt_obj = engine.create_checkpoint(epoch=1, best_metric_val=0.5, best_metric_name="loss")
    ckpt_path = ckpt_mgr.save(ckpt_obj, filename="checkpoint_epoch_1.pt")

    resumed_sampler = NegativeSampler(tracker, seed=1, rng_backend=backend, rng_algorithm=algo)
    loaded_ckpt = ckpt_mgr.load(ckpt_path)
    ckpt_mgr.verify_compatibility(loaded_ckpt, cfg)
    resumed_sampler.set_rng_state(loaded_ckpt.neg_sampler_rng_state)

    actual_next = resumed_sampler.sample_negatives_for_batch(
        triples[16:32],
        query_time=100.0,
        num_negatives=5,
        corrupt_entity=CorruptionMode.MIXED,
    )
    assert torch.equal(actual_next.pos_triples, expected_next.pos_triples)
    assert torch.equal(actual_next.neg_triples, expected_next.neg_triples)
    assert actual_next.corruption_modes == expected_next.corruption_modes

    # Cross-backend & cross-algorithm & raw-tensor rejection
    other_backend = BATCHED_NEG_BACKEND if backend == TORCH_LEGACY_BACKEND else TORCH_LEGACY_BACKEND
    other_algo = (
        TORCH_BATCHED_NEG_ALGORITHM
        if algo == TORCH_GENERATOR_ALGORITHM
        else TORCH_GENERATOR_ALGORITHM
    )
    other_sampler = NegativeSampler(
        tracker, seed=1, rng_backend=other_backend, rng_algorithm=other_algo
    )
    with pytest.raises(ValueError, match="Incompatible sampler backend"):
        other_sampler.set_rng_state(saved_state)

    wrong_algo_dict = dict(saved_state)
    wrong_algo_dict["rng_algorithm"] = other_algo
    with pytest.raises(ValueError, match="Incompatible RNG algorithm"):
        NegativeSampler(tracker, seed=1, rng_backend=backend, rng_algorithm=algo).set_rng_state(
            wrong_algo_dict
        )

    if backend == BATCHED_NEG_BACKEND:
        with pytest.raises(ValueError, match="Cannot silently restore untagged"):
            resumed_sampler.set_rng_state(saved_state["state"])


def test_negative_sampler_rejects_non_negative_backends_and_preserves_globals() -> None:
    """Reject cpp_csr on NegativeSampler and verify global RNG & label isolation."""
    tracker, triples = _build_tracker()

    with pytest.raises(ValueError, match="NegativeSampler does not support backend"):
        NegativeSampler(tracker, rng_backend=CPP_CSR_BACKEND, rng_algorithm=SPLITMIX64_ALGORITHM)

    # Defaults remain canonical torch_legacy / torch_generator
    default_pipe = TemporalTrainingDataPipeline()
    assert default_pipe.neg_generator.sampler.rng_backend == TORCH_LEGACY_BACKEND
    assert default_pipe.neg_generator.sampler.rng_algorithm == TORCH_GENERATOR_ALGORITHM

    # Global RNG isolation
    for backend, algo in (
        (TORCH_LEGACY_BACKEND, TORCH_GENERATOR_ALGORITHM),
        (BATCHED_NEG_BACKEND, TORCH_BATCHED_NEG_ALGORITHM),
    ):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        exp_py = random.random()
        exp_np = float(np.random.rand())
        exp_th = float(torch.rand(1).item())

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        s = NegativeSampler(tracker, seed=7, rng_backend=backend, rng_algorithm=algo)
        _ = s.sample_negatives_for_batch(triples, query_time=100.0, num_negatives=5)
        assert random.random() == exp_py
        assert float(np.random.rand()) == exp_np
        assert math.isclose(float(torch.rand(1).item()), exp_th)


def test_red_team_labels_do_not_influence_negative_sampling() -> None:
    """Ensure negative generation ignores external labels and matches across identical inputs."""
    events_clean = [_ev(10, f"U{i % 4}", f"S{i % 3}", f"D{i}") for i in range(40)] + [
        _ev(t * 10, f"U{i % 4}", f"S{i % 3}", f"D{(i * 7 + t * 11) % 40}")
        for t in range(2, 5)
        for i in range(24)
    ]
    p1 = TemporalTrainingDataPipeline(
        PipelineConfig(batch_size=8, num_negatives=5, max_collision_retries=20, seed=101)
    )
    p2 = TemporalTrainingDataPipeline(
        PipelineConfig(
            batch_size=8,
            num_negatives=5,
            max_collision_retries=20,
            seed=101,
            neg_rng_backend=BATCHED_NEG_BACKEND,
            neg_rng_algorithm=TORCH_BATCHED_NEG_ALGORITHM,
        )
    )
    p1_again = TemporalTrainingDataPipeline(
        PipelineConfig(batch_size=8, num_negatives=5, max_collision_retries=20, seed=101)
    )
    batches1 = list(p1.stream_batches(events_clean))
    batches1_again = list(p1_again.stream_batches(events_clean))
    batches2 = list(p2.stream_batches(events_clean))

    assert len(batches1) >= 2
    assert p1.neg_generator.metrics.exhaustion_dropped_negatives == 0
    assert p2.neg_generator.metrics.exhaustion_dropped_negatives == 0
    assert len(batches1) == len(batches1_again) == len(batches2)
    for b1, b1b, b2 in zip(batches1, batches1_again, batches2, strict=True):
        assert torch.equal(b1.pos_triples, b1b.pos_triples)
        assert torch.equal(b1.neg_triples, b1b.neg_triples)
        # Anchor sets match between legacy and batched_neg_v1
        assert torch.equal(b1.pos_triples, b2.pos_triples)
