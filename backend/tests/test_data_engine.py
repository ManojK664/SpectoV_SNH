"""Tests for ground-truth SCM simulation, do()-divergence, and ingestion."""

import numpy as np
import pytest

from causaltwin.data import (
    align_heterogeneous_streams,
    dataset_to_dataframe,
    list_scenarios,
    load_custom_csv,
    simulate_scenario,
)


def _mean_tail_failure(dataset_id: str, interventions: dict[str, float] | None = None) -> float:
    ds = simulate_scenario(
        dataset_id=dataset_id,
        n_steps=340,
        seed=42,
        interventions=interventions,
        intervene_from_step=250,
    )
    tail = [row.failure_prob or 0.0 for row in ds.rows[280:]]
    return float(np.mean(tail))


def test_all_registered_scenarios_simulate_cleanly() -> None:
    scenarios = list_scenarios()
    ids = {s.dataset_id for s in scenarios}
    assert {
        "canonical_scm",
        "smart_manufacturing",
        "cloud_microservices",
        "energy_microgrid",
    }.issubset(ids)

    for spec in scenarios:
        ds = simulate_scenario(spec.dataset_id, n_steps=120, seed=7)
        assert len(ds.rows) == 120
        df = dataset_to_dataframe(ds)
        assert spec.target_node in df.columns


def test_manufacturing_separates_spurious_proxy_from_true_root_cause() -> None:
    obs_ds = simulate_scenario("smart_manufacturing", n_steps=340, seed=42)
    df = dataset_to_dataframe(obs_ds)
    fan_corr = float(df["cooling_fan_rpm"].corr(df["bearing_failure_prob"]))
    assert fan_corr > 0.70

    baseline_risk = _mean_tail_failure("smart_manufacturing")
    proxy_do_risk = _mean_tail_failure(
        "smart_manufacturing", interventions={"cooling_fan_rpm": 1400.0}
    )
    root_do_risk = _mean_tail_failure(
        "smart_manufacturing", interventions={"spindle_feed_rate": 96.0}
    )

    assert baseline_risk > 0.45
    assert abs(baseline_risk - proxy_do_risk) < 0.08
    assert baseline_risk - root_do_risk > 0.25


def test_cloud_separates_log_proxy_from_cache_root_cause() -> None:
    obs_ds = simulate_scenario("cloud_microservices", n_steps=340, seed=42)
    df = dataset_to_dataframe(obs_ds)
    assert float(df["log_buffer_pct"].corr(df["service_outage_prob"])) > 0.70

    baseline = _mean_tail_failure("cloud_microservices")
    proxy_do = _mean_tail_failure("cloud_microservices", interventions={"log_buffer_pct": 20.0})
    root_do = _mean_tail_failure(
        "cloud_microservices", interventions={"cache_eviction_rate": 6.0}
    )

    assert abs(baseline - proxy_do) < 0.05
    assert baseline - root_do > 0.35


def test_heterogeneous_alignment_and_custom_csv_validation() -> None:
    telemetry = [
        {"timestamp": "2026-12-01T00:00:00Z", "feed": 100.0, "fail": 0.1},
        {"timestamp": "2026-12-01T00:02:00Z", "feed": 120.0, "fail": 0.5},
    ]
    events = [{"timestamp": "2026-12-01T00:01:05Z", "event_type": "spike"}]
    aligned, normalized_events = align_heterogeneous_streams(telemetry, events)
    assert len(aligned) == 3
    assert aligned["feed"].iloc[1] == pytest.approx(110.0)
    assert normalized_events[0].step == 1

    csv_rows = ["timestamp,sensor_a,ambient_load,failure_prob,event"]
    for i in range(25):
        ev = "overload" if i == 12 else ""
        csv_rows.append(f"2026-12-01T00:{i:02d}:00Z,{10 + i},{50 + i * 0.5},{min(0.95, i/30)},{ev}")

    ds = load_custom_csv(
        "\n".join(csv_rows),
        dataset_id="custom_demo",
        target_node="failure_prob",
        event_col="event",
    )
    assert len(ds.rows) == 25
    assert len(ds.events) == 1
    var_map = {v.name: v for v in ds.variables}
    assert var_map["sensor_a"].controllable is True
    assert var_map["ambient_load"].controllable is False
