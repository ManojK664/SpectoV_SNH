"""Tests for minimum-cost constrained optimizer, Pareto ranking, and explainability."""

import pytest

from causaltwin.causal import (
    InterventionOptimizer,
    StructuralCausalModel,
    check_backdoor_identifiability,
    discover_causal_graph,
    estimate_bootstrap_confidence,
)
from causaltwin.data import simulate_scenario
from causaltwin.schemas import InterventionSpec


@pytest.mark.parametrize(
    ("dataset_id", "proxy_var", "expected_controllable_causes"),
    [
        ("smart_manufacturing", "cooling_fan_rpm", {"spindle_feed_rate", "lubrication_pressure"}),
        ("cloud_microservices", "log_buffer_pct", {"cache_eviction_rate", "db_connection_pool"}),
        (
            "energy_microgrid",
            "harmonic_distortion_thd",
            {"battery_discharge_cap_pct", "inverter_reactive_setpoint"},
        ),
    ],
)
def test_optimizer_never_recommends_spurious_proxy_or_uncontrollable_nodes(
    dataset_id: str,
    proxy_var: str,
    expected_controllable_causes: set[str],
) -> None:
    ds = simulate_scenario(dataset_id, n_steps=400, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalModel().fit(ds, graph)
    rec = InterventionOptimizer(ds, scm, graph, target_threshold=0.15).recommend(top_k=4)

    assert len(rec.recommendations) >= 1
    top = rec.recommendations[0]
    assert top.predicted_failure_prob <= 0.16
    assert top.failure_reduction_abs > 0.50

    uncontrollable = {v.name for v in ds.variables if not v.controllable}
    for item in rec.recommendations:
        chosen_vars = {spec.variable for spec in item.interventions}
        assert chosen_vars.isdisjoint(uncontrollable)
        assert proxy_var not in chosen_vars
        assert chosen_vars & expected_controllable_causes
        ci_lo, ci_hi = item.confidence_interval
        assert ci_lo <= item.predicted_failure_prob <= ci_hi

    comp_map = {c.variable: c for c in rec.correlation_vs_causal}
    assert comp_map[proxy_var].naive_rank == 1
    assert comp_map[proxy_var].is_spurious_proxy is True
    assert comp_map[proxy_var].estimated_do_effect < 0.05


def test_pareto_multi_knob_search_produces_balanced_lower_risk_alternative() -> None:
    ds = simulate_scenario("smart_manufacturing", n_steps=400, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalModel().fit(ds, graph)
    opt = InterventionOptimizer(ds, scm, graph)

    singles = opt.search_single_interventions()
    multis = opt.search_multi_interventions()
    pareto = opt.pareto_rank([*singles, *multis])

    assert len(pareto) >= 2
    assert any(len(c.interventions) == 2 for c in pareto)


def test_backdoor_identifiability_and_bootstrap_uncertainty() -> None:
    ds = simulate_scenario("smart_manufacturing", n_steps=400, seed=42)
    graph = discover_causal_graph(ds)
    scm = StructuralCausalModel().fit(ds, graph)

    report = check_backdoor_identifiability(graph, treatment="spindle_feed_rate")
    assert report.identifiable is True
    assert "order_batch_load" in report.adjustment_set

    unc = estimate_bootstrap_confidence(
        ds,
        graph,
        [InterventionSpec(variable="spindle_feed_rate", delta_pct=-11.5)],
        n_bootstrap=16,
        fitted_scm=scm,
    )
    assert unc.ci_low <= unc.ci_high
    assert unc.mean_reduction_abs > 0.50
    assert 0.5 <= unc.confidence_score <= 0.99
