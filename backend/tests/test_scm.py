"""Unit and oracle-alignment tests for the Structural Causal Model engine."""

import numpy as np
import pytest

from causaltwin.causal import StructuralCausalModel
from causaltwin.data import simulate_scenario
from causaltwin.schemas import InterventionSpec


def _oracle_tail_failure(dataset_id: str, interventions: dict[str, float] | None = None) -> float:
    ds = simulate_scenario(
        dataset_id=dataset_id,
        n_steps=400,
        seed=42,
        interventions=interventions,
        intervene_from_step=300,
    )
    tail = [row.failure_prob or 0.0 for row in ds.rows[340:]]
    return float(np.mean(tail))


@pytest.mark.parametrize(
    "dataset_id",
    ["smart_manufacturing", "cloud_microservices", "energy_microgrid"],
)
def test_scm_fits_high_r2_and_reconstructs_observation(dataset_id: str) -> None:
    ds = simulate_scenario(dataset_id, n_steps=400, seed=42)
    scm = StructuralCausalModel().fit(ds)

    assert scm.equations[ds.target_node].r2_score >= 0.90
    recon = scm.reconstruct_step(-1)
    assert recon[ds.target_node] == pytest.approx(ds.rows[-1].values[ds.target_node], abs=1e-3)


@pytest.mark.parametrize(
    ("dataset_id", "root_var", "root_val", "proxy_var", "proxy_val", "mediator_var"),
    [
        (
            "smart_manufacturing",
            "spindle_feed_rate",
            98.0,
            "cooling_fan_rpm",
            1500.0,
            "bearing_temp",
        ),
        (
            "cloud_microservices",
            "cache_eviction_rate",
            8.0,
            "log_buffer_pct",
            25.0,
            "db_lock_wait_ms",
        ),
        (
            "energy_microgrid",
            "battery_discharge_cap_pct",
            85.0,
            "harmonic_distortion_thd",
            2.5,
            "bus_voltage_deviation",
        ),
    ],
)
def test_scm_do_calculus_matches_ground_truth_oracle(
    dataset_id: str,
    root_var: str,
    root_val: float,
    proxy_var: str,
    proxy_val: float,
    mediator_var: str,
) -> None:
    ds = simulate_scenario(dataset_id, n_steps=400, seed=42)
    scm = StructuralCausalModel().fit(ds)

    oracle_base = _oracle_tail_failure(dataset_id)
    oracle_proxy = _oracle_tail_failure(dataset_id, interventions={proxy_var: proxy_val})
    oracle_root = _oracle_tail_failure(dataset_id, interventions={root_var: root_val})

    sim_proxy = scm.intervene(
        [InterventionSpec(variable=proxy_var, target_value=proxy_val)],
        horizon_steps=25,
    )
    sim_root = scm.intervene(
        [InterventionSpec(variable=root_var, target_value=root_val)],
        horizon_steps=25,
    )

    assert abs(oracle_base - oracle_proxy) < 0.08
    assert abs(sim_proxy.failure_reduction_abs) < 0.05

    oracle_drop = oracle_base - oracle_root
    assert oracle_drop > 0.25
    assert sim_root.failure_reduction_abs > 0.25
    assert sim_root.intervened_failure_prob < sim_root.baseline_failure_prob

    deltas_by_var = {d.variable: d for d in sim_root.node_deltas}
    assert abs(deltas_by_var[mediator_var].delta) > 0.1


def test_counterfactual_replay_preserves_proxy_invariance_and_mitigates_peak() -> None:
    ds = simulate_scenario("smart_manufacturing", n_steps=400, seed=42)
    scm = StructuralCausalModel().fit(ds)

    cf_proxy = scm.counterfactual(
        [InterventionSpec(variable="cooling_fan_rpm", delta_pct=-20.0)],
        horizon_steps=25,
    )
    cf_root = scm.counterfactual(
        [InterventionSpec(variable="spindle_feed_rate", delta_pct=-18.0)],
        horizon_steps=25,
    )

    assert len(cf_root.observed_trajectory) == 25
    assert len(cf_root.counterfactual_trajectory) == 25
    assert abs(cf_proxy.failure_reduction_abs) < 0.02
    assert cf_root.failure_reduction_abs > 0.40
    assert cf_root.confidence_low <= cf_root.intervened_failure_prob <= cf_root.confidence_high
