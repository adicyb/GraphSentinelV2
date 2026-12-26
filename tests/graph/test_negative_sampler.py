"""Comprehensive test suite for NegativeSampler under Decision A10 and Step 3.2.2.

Validates:
1. test_cold_start_skip_telemetry_metrics
2. test_mixed_corruption_attempted_vs_accepted_observability
3. test_multi_partition_historical_triple_isolation
4. test_exact_triple_collision_resampling
5. test_retry_exhaustion_drops_sample
6. test_degree_aware_distribution_statistical_fit
7. test_reproducibility_with_identical_seeds
8. test_global_rng_isolation
9. test_current_timestamp_entity_exclusion
10. test_committed_vs_uncommitted_entity_eligibility
11. test_tuple_key_collision_correctness
12. test_empty_input_handling
13. test_invalid_corruption_modes_rejected
14. test_label_independence
"""

from __future__ import annotations

import sys

import pytest
import torch

from graphsentinel.graph.negative_sampler import (
    CorruptionMode,
    NegativeBatch,
    NegativeSampler,
    NegativeSamplerMetrics,
    NegativeSamplingStrategy,
)
from graphsentinel.graph.temporal_tracker import TemporalGraphTracker


def _create_seeded_tracker() -> tuple[TemporalGraphTracker, dict[str, int], dict[str, int]]:
    """Helper creating a tracker with committed canonical events across multiple timestamps."""
    tracker = TemporalGraphTracker()

    # Commit batch 1 at t=100.0: U1 logs into D1 from S1; U2 logs into D2 from S2
    tracker.stage_event(100.0, "U1", "S1", "D1")
    tracker.stage_event(100.0, "U2", "S2", "D2")
    tracker.commit_timestamp_batch(100.0)

    # Commit batch 2 at t=200.0: U1 logs into D2 from S1; U3 logs into D3 from S3
    tracker.stage_event(200.0, "U1", "S1", "D2")
    tracker.stage_event(200.0, "U3", "S3", "D3")
    tracker.commit_timestamp_batch(200.0)

    user_map = {
        "U1": tracker.indexer.lookup_user("U1"),
        "U2": tracker.indexer.lookup_user("U2"),
        "U3": tracker.indexer.lookup_user("U3"),
    }
    host_map = {
        "S1": tracker.indexer.lookup_host("S1"),
        "S2": tracker.indexer.lookup_host("S2"),
        "S3": tracker.indexer.lookup_host("S3"),
        "D1": tracker.indexer.lookup_host("D1"),
        "D2": tracker.indexer.lookup_host("D2"),
        "D3": tracker.indexer.lookup_host("D3"),
    }
    return tracker, user_map, host_map


def test_cold_start_skip_telemetry_metrics() -> None:
    """Revision 10 Test 1: Verify mode-specific cold-start eligibility and skip metrics."""
    tracker, user_map, host_map = _create_seeded_tracker()

    u1 = user_map["U1"]
    s1 = host_map["S1"]
    d1 = host_map["D1"]

    # Intern new cold-start entities that have never been committed
    u_cold = tracker.indexer.intern_user("U_COLD")
    s_cold = tracker.indexer.intern_host("S_COLD")
    d_cold = tracker.indexer.intern_host("D_COLD")

    sampler = NegativeSampler(tracker, seed=42)
    assert isinstance(sampler.metrics, NegativeSamplerMetrics)
    q_time = 300.0

    # 1. Destination corruption requires uncorrupted user u and source host s to be active
    # Case A: user is cold start
    batch_dst_u = sampler.sample_negatives_for_batch(
        [(u_cold, s1, d1)], query_time=q_time, corrupt_entity=CorruptionMode.DST_HOST
    )
    assert batch_dst_u.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_dst_due_to_user == 1
    assert sampler.metrics.attempted_dst_corruptions == 1
    assert sampler.metrics.accepted_dst_corruptions == 0

    # Case B: source host is cold start
    batch_dst_s = sampler.sample_negatives_for_batch(
        [(u1, s_cold, d1)], query_time=q_time, corrupt_entity=CorruptionMode.DST_HOST
    )
    assert batch_dst_s.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_dst_due_to_src_host == 1
    assert sampler.metrics.attempted_dst_corruptions == 2
    assert sampler.metrics.accepted_dst_corruptions == 0

    # 2. Source host corruption requires uncorrupted user u and destination host d to be active
    # Case A: user is cold start
    batch_src_u = sampler.sample_negatives_for_batch(
        [(u_cold, s1, d1)], query_time=q_time, corrupt_entity=CorruptionMode.SRC_HOST
    )
    assert batch_src_u.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_src_due_to_user == 1
    assert sampler.metrics.attempted_src_corruptions == 1

    # Case B: destination host is cold start
    batch_src_d = sampler.sample_negatives_for_batch(
        [(u1, s1, d_cold)], query_time=q_time, corrupt_entity=CorruptionMode.SRC_HOST
    )
    assert batch_src_d.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_src_due_to_dst_host == 1
    assert sampler.metrics.attempted_src_corruptions == 2

    # 3. User corruption requires uncorrupted source host s and destination host d to be active
    # Case A: source host is cold start
    batch_usr_s = sampler.sample_negatives_for_batch(
        [(u1, s_cold, d1)], query_time=q_time, corrupt_entity=CorruptionMode.USER
    )
    assert batch_usr_s.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_user_due_to_src_host == 1
    assert sampler.metrics.attempted_user_corruptions == 1

    # Case B: destination host is cold start
    batch_usr_d = sampler.sample_negatives_for_batch(
        [(u1, s1, d_cold)], query_time=q_time, corrupt_entity=CorruptionMode.USER
    )
    assert batch_usr_d.pos_triples.size(0) == 0
    assert sampler.metrics.skipped_cold_start_user_due_to_dst_host == 1
    assert sampler.metrics.attempted_user_corruptions == 2

    # 4. Valid known event succeeds
    valid_batch = sampler.sample_negatives_for_batch(
        [(u1, s1, d1)], query_time=q_time, corrupt_entity=CorruptionMode.DST_HOST
    )
    assert valid_batch.pos_triples.size(0) == 1
    assert sampler.metrics.accepted_dst_corruptions == 1


def test_mixed_corruption_attempted_vs_accepted_observability() -> None:
    """Revision 10 Test 2: Verify Bernoulli(0.5) attempts and divergent accepted shares."""
    tracker = TemporalGraphTracker()

    # Commit baseline activity: multiple servers and workstations
    tracker.stage_event(100.0, "U1", "S1", "D1")
    tracker.stage_event(100.0, "U2", "S2", "D2")
    tracker.stage_event(100.0, "U1", "S3", "D3")
    tracker.stage_event(100.0, "U2", "S4", "D4")
    tracker.commit_timestamp_batch(100.0)

    u1 = tracker.indexer.lookup_user("U1")
    s1 = tracker.indexer.lookup_host("S1")
    d1 = tracker.indexer.lookup_host("D1")

    # Generate 1,000 synthetic events at t=200.0
    # 500 events have known entities (U1, S1, D1)
    # 500 events have a cold-start workstation (U1, S_NEW_k, D1)
    events: list[tuple[int, int, int]] = []
    for _ in range(500):
        events.append((u1, s1, d1))
    for i in range(500):
        s_new = tracker.indexer.intern_host(f"S_NEW_{i}")
        events.append((u1, s_new, d1))

    sampler = NegativeSampler(tracker, seed=1337)
    batch = sampler.sample_negatives_for_batch(
        events, query_time=200.0, corrupt_entity=CorruptionMode.MIXED
    )

    m = sampler.metrics
    # 1. Attempted counts must sum to 1000 and converge to ~500 each under Bernoulli(0.5)
    assert m.attempted_dst_corruptions + m.attempted_src_corruptions == 1000
    assert 430 <= m.attempted_dst_corruptions <= 570
    assert 430 <= m.attempted_src_corruptions <= 570

    # 2. In destination corruption, S_NEW_k causes a cold-start skip
    assert m.skipped_cold_start_dst_due_to_src_host > 0

    # 3. In source corruption, uncorrupted entities are U1 and D1, which ARE active
    # Therefore, source corruption has a much higher acceptance rate than destination corruption
    assert m.accepted_src_corruptions > m.accepted_dst_corruptions

    # 4. Accepted share naturally diverges from attempted 50/50 without silent rebalancing
    assert m.accepted_dst_share < 0.45
    assert m.accepted_src_share > 0.55
    assert batch.pos_triples.size(0) == m.accepted_dst_corruptions + m.accepted_src_corruptions


def test_multi_partition_historical_triple_isolation() -> None:
    """Revision 10 Test 3: Causal isolation across Decision D4 split boundaries."""
    tracker = TemporalGraphTracker()

    # Training partition event: t=100,000 < 691,200
    tracker.stage_event(100000.0, "U1", "S1", "D1")
    tracker.stage_event(100000.0, "U2", "S2", "D2")
    tracker.commit_timestamp_batch(100000.0)

    # Validation partition event: t=700,000 >= 691,200 (Decision D4)
    tracker.stage_event(700000.0, "U1", "S1", "D3")
    tracker.stage_event(700000.0, "U_VAL", "S_VAL", "D_VAL")
    tracker.commit_timestamp_batch(700000.0)

    u1 = tracker.indexer.lookup_user("U1")
    s1 = tracker.indexer.lookup_host("S1")
    d1 = tracker.indexer.lookup_host("D1")
    d3 = tracker.indexer.lookup_host("D3")

    sampler = NegativeSampler(tracker, seed=42)

    # Query during Training period at t=200,000.0
    batch_train = sampler.sample_negatives_for_batch(
        [(u1, s1, d1)], query_time=200000.0, corrupt_entity=CorruptionMode.DST_HOST
    )

    # D3 and D_VAL were only committed at t=700,000.0
    # Therefore, they MUST NOT appear in negatives generated for t=200,000.0
    neg_dst = int(batch_train.neg_triples[0, 2])
    assert neg_dst != d3
    assert neg_dst != tracker.indexer.lookup_host("D_VAL")

    # Triple (U1, S1, D3) is NOT historical at t=200,000
    assert not tracker.is_historical_triple(u1, s1, d3, 200000.0)
    # But it IS historical at t=800,000
    assert tracker.is_historical_triple(u1, s1, d3, 800000.0)


def test_exact_triple_collision_resampling() -> None:
    """Revision 10 Test 4: Historical triple collisions trigger resample retries until valid."""
    tracker = TemporalGraphTracker()

    # Commit triples: (U1, S1, D1), (U1, S1, D2), (U1, S1, D3)
    # And (U2, S2, D4)
    tracker.stage_event(100.0, "U1", "S1", "D1")
    tracker.stage_event(100.0, "U1", "S1", "D2")
    tracker.stage_event(100.0, "U1", "S1", "D3")
    tracker.stage_event(100.0, "U2", "S2", "D4")
    tracker.commit_timestamp_batch(100.0)

    u1 = tracker.indexer.lookup_user("U1")
    s1 = tracker.indexer.lookup_host("S1")
    d1 = tracker.indexer.lookup_host("D1")
    d4 = tracker.indexer.lookup_host("D4")

    # Positive event is (U1, S1, D1) at t=200.0
    # Available destination hosts in active universe are {D1, D2, D3, D4}
    # D1 collides with positive event
    # D2 collides with historical triple (U1, S1, D2)
    # D3 collides with historical triple (U1, S1, D3)
    # Only D4 is a valid negative!
    sampler = NegativeSampler(tracker, max_collision_retries=20, seed=42)
    events = [(u1, s1, d1)] * 5
    batch = sampler.sample_negatives_for_batch(
        events, query_time=200.0, corrupt_entity=CorruptionMode.DST_HOST
    )

    assert batch.pos_triples.size(0) == 5
    for i in range(5):
        assert int(batch.neg_triples[i, 2]) == d4
    assert sampler.metrics.triple_collision_retries > 0
    assert sampler.metrics.accepted_dst_corruptions == 5


def test_retry_exhaustion_drops_sample() -> None:
    """Revision 10 Test 5: Exhausting max retries drops negative sample and updates metric."""
    tracker = TemporalGraphTracker()

    # Only one destination host D1 exists in the historical graph
    tracker.stage_event(100.0, "U1", "S1", "D1")
    tracker.commit_timestamp_batch(100.0)

    u1 = tracker.indexer.lookup_user("U1")
    s1 = tracker.indexer.lookup_host("S1")
    d1 = tracker.indexer.lookup_host("D1")

    # Positive event (U1, S1, D1) at t=200.0
    # The only candidate host is D1, which always collides
    sampler = NegativeSampler(tracker, max_collision_retries=5, seed=42)
    batch = sampler.sample_negatives_for_batch(
        [(u1, s1, d1)], query_time=200.0, corrupt_entity=CorruptionMode.DST_HOST
    )

    # Sample must be dropped
    assert batch.pos_triples.size(0) == 0
    assert batch.neg_triples.size(0) == 0
    assert sampler.metrics.triple_collision_retries == 5
    assert sampler.metrics.exhaustion_dropped_negatives == 1
    assert sampler.metrics.accepted_dst_corruptions == 0


def test_degree_aware_distribution_statistical_fit() -> None:
    """Revision 10 Test 6: Verify (R3 in_degree) ** 0.75 sampling frequency distribution."""
    tracker = TemporalGraphTracker()

    # Create destination hosts with controlled R3 in-degrees:
    # Host DA: 1 in-edge
    # Host DB: 16 in-edges
    # Host DC: 81 in-edges
    # Weights under ** 0.75:
    # 1 ** 0.75 = 1
    # 16 ** 0.75 = 8
    # 81 ** 0.75 = 27
    # Total = 36. Proportions: DA = 1/36 (~2.78%), DB = 8/36 (~22.22%), DC = 27/36 (~75.00%)

    # R3 communication edges (src_host -> dst_host)
    # DA receives from S0
    tracker.stage_event(100.0, "U0", "S0", "DA")

    # DB receives from 16 distinct source hosts S_B_0 ... S_B_15
    for i in range(16):
        tracker.stage_event(100.0, f"UB_{i}", f"SB_{i}", "DB")

    # DC receives from 81 distinct source hosts S_C_0 ... S_C_80
    for i in range(81):
        tracker.stage_event(100.0, f"UC_{i}", f"SC_{i}", "DC")

    # User U_TEST at workstation S_TEST logging into D_ORIGIN
    tracker.stage_event(100.0, "U_TEST", "S_TEST", "D_ORIGIN")
    tracker.commit_timestamp_batch(100.0)

    da_id = tracker.indexer.lookup_host("DA")
    db_id = tracker.indexer.lookup_host("DB")
    dc_id = tracker.indexer.lookup_host("DC")
    d_orig = tracker.indexer.lookup_host("D_ORIGIN")

    u_test = tracker.indexer.lookup_user("U_TEST")
    s_test = tracker.indexer.lookup_host("S_TEST")

    sampler = NegativeSampler(tracker, degree_power=0.75, max_collision_retries=10, seed=12345)

    n_samples = 6000
    events = [(u_test, s_test, d_orig)] * n_samples

    batch = sampler.sample_negatives_for_batch(
        events,
        query_time=200.0,
        strategy=NegativeSamplingStrategy.DEGREE_AWARE,
        corrupt_entity=CorruptionMode.DST_HOST,
    )

    assert batch.neg_triples.size(0) == n_samples
    sampled_dsts = batch.neg_triples[:, 2].tolist()

    count_a = sampled_dsts.count(da_id)
    count_b = sampled_dsts.count(db_id)
    count_c = sampled_dsts.count(dc_id)

    # Only DA, DB, DC exist in committed history prior to t=250
    total = count_a + count_b + count_c
    assert total == n_samples

    p_a = count_a / total
    p_b = count_b / total
    p_c = count_c / total

    expected_a = 1.0 / 36.0  # 0.0278
    expected_b = 8.0 / 36.0  # 0.2222
    expected_c = 27.0 / 36.0  # 0.7500

    # Tolerance within 2.5 percentage points
    assert abs(p_a - expected_a) < 0.025, f"p_a={p_a:.4f}, expected={expected_a:.4f}"
    assert abs(p_b - expected_b) < 0.025, f"p_b={p_b:.4f}, expected={expected_b:.4f}"
    assert abs(p_c - expected_c) < 0.025, f"p_c={p_c:.4f}, expected={expected_c:.4f}"
    assert sampler.metrics.degree_aware_negatives_generated == n_samples


def test_reproducibility_with_identical_seeds() -> None:
    """Verify bit-for-bit identical outputs when initialized with identical seeds."""
    tracker, user_map, host_map = _create_seeded_tracker()

    u1 = user_map["U1"]
    s1 = host_map["S1"]
    d1 = host_map["D1"]

    events = [(u1, s1, d1)] * 50

    sampler_1 = NegativeSampler(tracker, seed=999)
    batch_1 = sampler_1.sample_negatives_for_batch(
        events, query_time=300.0, corrupt_entity=CorruptionMode.MIXED
    )

    sampler_2 = NegativeSampler(tracker, seed=999)
    batch_2 = sampler_2.sample_negatives_for_batch(
        events, query_time=300.0, corrupt_entity=CorruptionMode.MIXED
    )

    assert torch.equal(batch_1.pos_triples, batch_2.pos_triples)
    assert torch.equal(batch_1.neg_triples, batch_2.neg_triples)
    assert batch_1.corruption_modes == batch_2.corruption_modes

    # Different seed produces divergent output
    sampler_3 = NegativeSampler(tracker, seed=111)
    batch_3 = sampler_3.sample_negatives_for_batch(
        events, query_time=300.0, corrupt_entity=CorruptionMode.MIXED
    )
    assert not torch.equal(batch_1.neg_triples, batch_3.neg_triples)


def test_global_rng_isolation() -> None:
    """Verify negative sampling uses strictly isolated generator and does not mutate global RNG."""
    tracker, user_map, host_map = _create_seeded_tracker()

    u1 = user_map["U1"]
    s1 = host_map["S1"]
    d1 = host_map["D1"]

    torch.manual_seed(12345)
    rng_state_before = torch.get_rng_state()

    sampler = NegativeSampler(tracker, seed=42)
    sampler.sample_negatives_for_batch(
        [(u1, s1, d1)] * 100, query_time=300.0, corrupt_entity=CorruptionMode.MIXED
    )

    rng_state_after = torch.get_rng_state()
    assert torch.equal(rng_state_before, rng_state_after), "Global RNG state was mutated!"


def test_current_timestamp_entity_exclusion() -> None:
    """Entities occurring at current query timestamp t are excluded from candidate universe."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U_OLD", "S_OLD", "D_OLD")
    tracker.commit_timestamp_batch(100.0)

    # At t=200.0, stage a new event but do NOT commit it
    tracker.stage_event(200.0, "U_STAGED", "S_STAGED", "D_STAGED")

    sampler = NegativeSampler(tracker, seed=42)
    u_old = tracker.indexer.lookup_user("U_OLD")
    s_old = tracker.indexer.lookup_host("S_OLD")
    d_old = tracker.indexer.lookup_host("D_OLD")

    batch = sampler.sample_negatives_for_batch(
        [(u_old, s_old, d_old)] * 20,
        query_time=200.0,
        corrupt_entity=CorruptionMode.DST_HOST,
    )

    d_staged_id = tracker.indexer.lookup_host("D_STAGED")
    # D_STAGED must not be sampled
    assert d_staged_id not in batch.neg_triples[:, 2].tolist()


def test_committed_vs_uncommitted_entity_eligibility() -> None:
    """Entities interned by EntityIndexer but without committed edge history are ineligible."""
    tracker = TemporalGraphTracker()
    tracker.stage_event(100.0, "U_COMMITTED", "S_COMMITTED", "D_COMMITTED")
    tracker.commit_timestamp_batch(100.0)

    # Intern phantom entities without committing any events
    tracker.indexer.intern_user("U_PHANTOM")
    tracker.indexer.intern_host("H_PHANTOM")

    sampler = NegativeSampler(tracker, seed=42)
    users, _, dst_hosts, _, src_hosts, _, _ = sampler._get_active_entity_universes(200.0)

    phantom_u_id = tracker.indexer.lookup_user("U_PHANTOM")
    phantom_h_id = tracker.indexer.lookup_host("H_PHANTOM")

    assert phantom_u_id not in users
    assert phantom_h_id not in dst_hosts
    assert phantom_h_id not in src_hosts


def test_tuple_key_collision_correctness() -> None:
    """Collision checking validates exact (u, s, d) tuples, avoiding cross-entity false checks."""
    tracker = TemporalGraphTracker()
    # (U1, S1, D1) committed
    tracker.stage_event(100.0, "U1", "S1", "D1")
    # (U2, S1, D2) committed
    tracker.stage_event(100.0, "U2", "S1", "D2")
    tracker.commit_timestamp_batch(100.0)

    u1 = tracker.indexer.lookup_user("U1")
    s1 = tracker.indexer.lookup_host("S1")
    d2 = tracker.indexer.lookup_host("D2")

    # (U1, S1, D2) has NOT occurred
    assert not tracker.is_historical_triple(u1, s1, d2, 200.0)
    # Even though D2 occurred with U2, and U1 occurred with S1, the triple (U1, S1, D2) is valid
    sampler = NegativeSampler(tracker, seed=42)
    batch = sampler.sample_negatives_for_batch(
        [(u1, s1, tracker.indexer.lookup_host("D1"))],
        query_time=200.0,
        corrupt_entity=CorruptionMode.DST_HOST,
    )
    # Negative destination can legitimately be D2
    assert batch.neg_triples.size(0) == 1
    assert int(batch.neg_triples[0, 2]) == d2


def test_empty_input_handling() -> None:
    """Empty positive batch returns empty NegativeBatch without errors."""
    tracker, _, _ = _create_seeded_tracker()
    sampler = NegativeSampler(tracker)

    # Empty list
    batch_list = sampler.sample_negatives_for_batch([], query_time=200.0)
    assert isinstance(batch_list, NegativeBatch)
    assert batch_list.pos_triples.size(0) == 0
    assert batch_list.neg_triples.size(0) == 0

    # Empty tensor
    batch_tensor = sampler.sample_negatives_for_batch(
        torch.empty((0, 3), dtype=torch.long), query_time=200.0
    )
    assert batch_tensor.pos_triples.size(0) == 0
    assert batch_tensor.neg_triples.size(0) == 0


def test_invalid_corruption_modes_rejected() -> None:
    """Invalid corruption modes or invalid input tensors raise appropriate errors."""
    tracker, user_map, host_map = _create_seeded_tracker()
    sampler = NegativeSampler(tracker)

    u1 = user_map["U1"]
    s1 = host_map["S1"]
    d1 = host_map["D1"]

    with pytest.raises(ValueError, match="is not a valid CorruptionMode"):
        # Cast to ignore typing in test
        sampler.sample_negatives_for_batch(
            [(u1, s1, d1)], query_time=200.0, corrupt_entity="non_existent_mode"  # type: ignore
        )

    # Negative IDs
    with pytest.raises(ValueError, match="Negative entity ID"):
        sampler.sample_negatives_for_batch([(-1, s1, d1)], query_time=200.0)

    # Non-integer tensor
    with pytest.raises(TypeError, match="integer tensor"):
        sampler.sample_negatives_for_batch(
            torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32), query_time=200.0
        )

    # Wrong shape
    with pytest.raises(ValueError, match="shape \\[B, 3\\]"):
        sampler.sample_negatives_for_batch(
            torch.tensor([[1, 2]], dtype=torch.long), query_time=200.0
        )


def test_label_independence() -> None:
    """Verify that negative sampler module has zero imports or dependencies on evaluation labels."""
    sampler_module = sys.modules["graphsentinel.graph.negative_sampler"]
    # Check that labels are not imported anywhere in negative_sampler module
    imported_module_names = [
        name for name, val in sampler_module.__dict__.items() if isinstance(val, type(sys))
    ]
    for mod_name in imported_module_names:
        assert "label" not in mod_name.lower()
        assert "redteam" not in mod_name.lower()


def test_multiple_negatives_per_positive() -> None:
    """Verify num_negatives > 1 produces correctly shaped [B, K, 3] tensors without duplicates."""
    tracker = TemporalGraphTracker()
    # Commit multiple destination servers
    for i in range(10):
        tracker.stage_event(100.0, f"U{i}", f"S{i}", f"D{i}")
    tracker.commit_timestamp_batch(100.0)

    u0 = tracker.indexer.lookup_user("U0")
    s0 = tracker.indexer.lookup_host("S0")
    d0 = tracker.indexer.lookup_host("D0")

    sampler = NegativeSampler(tracker, seed=42)
    batch = sampler.sample_negatives_for_batch(
        [(u0, s0, d0)], query_time=200.0, num_negatives=3, corrupt_entity=CorruptionMode.DST_HOST
    )

    assert batch.pos_triples.size() == (1, 3)
    assert batch.neg_triples.size() == (1, 3, 3)
    # Check that all 3 negative destination hosts are distinct
    neg_dsts = batch.neg_triples[0, :, 2].tolist()
    assert len(set(neg_dsts)) == 3
    # Check that none are the positive event destination host
    assert d0 not in neg_dsts
