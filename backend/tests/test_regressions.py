"""Regression tests for constant channels, collinearity, and counterfactual edge cases."""

import pytest

from causaltwin.causal import (
    StructuralCausalModel,
    check_backdoor_identifiability,
    discover_causal_graph,
)
from causaltwin.data import load_custom_json, simulate_scenario
from causaltwin.schemas import InterventionSpec


def test_constant_and_collinear_channels_do_not_crash_discovery_or_scm() -> None:
    records = []
    for i in range(45):
        x = 20.0 + 0.5 * i
        records.append(
            {
                "timestamp": f"2026-12-05T00:{i:02d}:00Z",
                "driver": x,
                "collinear_copy": x * 2.0,
                "flat_sensor": 42.0,
                "failure_prob": min(0.95, max(0.05, 0.02 * i)),
            }
        )

    ds = load_custom_json(
        records=records,
        dataset_id="edge_collinear",
        target_node="failure_prob",
        controllable_cols=["driver"],
    )
    graph = discover_causal_graph(ds)
    assert graph.target_node == "failure_prob"

    scm = StructuralCausalModel().fit(ds, graph)
    sim = scm.intervene([InterventionSpec(variable="driver", delta_pct=-25.0)], horizon_steps=15)
    assert 0.0 <= sim.intervened_failure_prob <= 1.0
    assert sim.confidence_low <= sim.intervened_failure_prob <= sim.confidence_high


def test_counterfactual_zero_delta_matches_observed_trajectory() -> None:
    ds = simulate_scenario("smart_manufacturing", n_steps=200, seed=42)
    scm = StructuralCausalModel().fit(ds)
    cur_feed = ds.rows[-1].values["spindle_feed_rate"]

    cf = scm.counterfactual(
        [InterventionSpec(variable="spindle_feed_rate", target_value=cur_feed)],
        horizon_steps=10,
    )
    assert len(cf.observed_trajectory) == 10
    assert len(cf.counterfactual_trajectory) == 10
    assert cf.failure_reduction_abs == pytest.approx(0.0, abs=0.05)


def test_identifiability_handles_missing_and_target_nodes_gracefully() -> None:
    ds = simulate_scenario("canonical_scm", n_steps=120, seed=7)
    graph = discover_causal_graph(ds)

    missing = check_backdoor_identifiability(graph, treatment="unknown_sensor")
    assert missing.identifiable is False

    valid = check_backdoor_identifiability(graph, treatment="root_input")
    assert valid.identifiable is True
