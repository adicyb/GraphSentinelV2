"""Unit tests for AsOfEdgeHistory enforcing as-of causal edge attribute queries."""

import math

import pytest

from graphsentinel.graph.edge_history import COLD_START_ATTRIBUTES, AsOfEdgeHistory
from graphsentinel.graph.schema import REL_R1, REL_R2, REL_R3


def test_as_of_causal_query_boundaries() -> None:
    history = AsOfEdgeHistory()
    # Record events on edge (0, 1) in R1 at t=100, t=200, t=300
    history.record_occurrence(REL_R1, 0, 1, 100.0)
    history.record_occurrence(REL_R1, 0, 1, 200.0)
    history.record_occurrence(REL_R1, 0, 1, 300.0)

    # 1. Query prior to first event (t=50) -> cold start
    assert history.get_as_of(REL_R1, 0, 1, 50.0) == COLD_START_ATTRIBUTES
    assert not history.is_historically_visible(REL_R1, 0, 1, 50.0)

    # 2. Query at exact first timestamp (t=100) -> strictly earlier only (t' < 100), so count=0!
    assert history.get_as_of(REL_R1, 0, 1, 100.0) == COLD_START_ATTRIBUTES

    # 3. Query after first event (t=150) -> count=1, first=100, last=100, log_interval=ln(1 + 50)
    attr_150 = history.get_as_of(REL_R1, 0, 1, 150.0)
    assert attr_150[0] == 1
    assert attr_150[1] == 100.0
    assert attr_150[2] == 100.0
    assert math.isclose(attr_150[3], math.log1p(50.0), rel_tol=1e-5)
    assert history.is_historically_visible(REL_R1, 0, 1, 150.0)

    # 4. Query after second event (t=250) -> count=2, first=100, last=200
    attr_250 = history.get_as_of(REL_R1, 0, 1, 250.0)
    assert attr_250[0] == 2
    assert attr_250[1] == 100.0
    assert attr_250[2] == 200.0
    assert math.isclose(attr_250[3], math.log1p(50.0), rel_tol=1e-5)

    # 5. Query after third event (t=350) -> count=3, first=100, last=300
    attr_350 = history.get_as_of(REL_R1, 0, 1, 350.0)
    assert attr_350[0] == 3
    assert attr_350[1] == 100.0
    assert attr_350[2] == 300.0
    assert math.isclose(attr_350[3], math.log1p(50.0), rel_tol=1e-5)


def test_as_of_edge_attribute_causality_invariant() -> None:
    """Concrete invariant test requested in design review:

    1. Create a historical edge at t1=100.
    2. Query as-of t2=200 (asserting recurrence_count=1, last_seen=100).
    3. Introduce a later repeated event at t3=300 (incrementing total count to 2).
    4. Re-query as-of t2=200: assert features and state remain bit-for-bit identical!
    """
    history = AsOfEdgeHistory()

    # Step 1: Create historical edge at t1 = 100.0
    history.record_occurrence(REL_R1, 10, 20, 100.0)

    # Step 2: Query as-of t2 = 200.0
    attrs_at_t2_initial = history.get_as_of(REL_R1, 10, 20, 200.0)
    assert attrs_at_t2_initial[0] == 1  # count = 1
    assert attrs_at_t2_initial[1] == 100.0  # first = 100.0
    assert attrs_at_t2_initial[2] == 100.0  # last = 100.0
    assert math.isclose(attrs_at_t2_initial[3], math.log1p(100.0), rel_tol=1e-5)

    # Step 3: Introduce a later repeated event at t3 = 300.0
    history.record_occurrence(REL_R1, 10, 20, 300.0)

    # Total cumulative count has grown
    attrs_at_t4 = history.get_as_of(REL_R1, 10, 20, 400.0)
    assert attrs_at_t4[0] == 2
    assert attrs_at_t4[2] == 300.0

    # Step 4: Re-query as-of t2 = 200.0
    # Must remain bit-for-bit identical to the initial query prior to t3 being introduced!
    attrs_at_t2_after_t3 = history.get_as_of(REL_R1, 10, 20, 200.0)
    assert attrs_at_t2_after_t3 == attrs_at_t2_initial
    assert attrs_at_t2_after_t3[0] == 1
    assert attrs_at_t2_after_t3[1] == 100.0
    assert attrs_at_t2_after_t3[2] == 100.0


def test_historical_repeated_edge_visibility_not_removed() -> None:
    """Verifies historical edges remain visible and are never cleared on repeat."""
    history = AsOfEdgeHistory()
    history.record_occurrence(REL_R1, 5, 15, 10.0)

    # Historical edge is visible at t=20
    assert history.is_historically_visible(REL_R1, 5, 15, 20.0)
    edges_20, attrs_20 = history.get_active_edges_as_of(REL_R1, 20.0)
    assert (5, 15) in edges_20
    assert attrs_20[0][0] == 1

    # Record repeated event at t=20
    history.record_occurrence(REL_R1, 5, 15, 20.0)

    # Historical edge is still visible at t=30, count incremented
    assert history.is_historically_visible(REL_R1, 5, 15, 30.0)
    edges_30, attrs_30 = history.get_active_edges_as_of(REL_R1, 30.0)
    assert (5, 15) in edges_30
    assert attrs_30[0][0] == 2


def test_multi_relation_coverage() -> None:
    """Verifies that R1, R2, and R3 maintain independent as-of causal state."""
    history = AsOfEdgeHistory()
    history.record_occurrence(REL_R1, 1, 2, 10.0)
    history.record_occurrence(REL_R2, 1, 3, 20.0)
    history.record_occurrence(REL_R3, 3, 2, 30.0)

    # Query as-of t=25.0:
    # R1 occurred at 10.0 -> visible (count=1)
    # R2 occurred at 20.0 -> visible (count=1)
    # R3 occurred at 30.0 -> NOT visible (count=0)
    assert history.get_as_of(REL_R1, 1, 2, 25.0)[0] == 1
    assert history.get_as_of(REL_R2, 1, 3, 25.0)[0] == 1
    assert history.get_as_of(REL_R3, 3, 2, 25.0) == COLD_START_ATTRIBUTES


def test_chronological_monotonicity_enforcement() -> None:
    history = AsOfEdgeHistory()
    history.record_occurrence(REL_R1, 1, 2, 100.0)
    with pytest.raises(ValueError, match="Chronological monotonicity violated"):
        history.record_occurrence(REL_R1, 1, 2, 50.0)
