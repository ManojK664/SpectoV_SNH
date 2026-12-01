"""Cloud Microservices and Energy Microgrid Digital Twin scenarios."""

import numpy as np

from causaltwin.data.generator import ScenarioDefinition, _sigmoid, register_scenario
from causaltwin.schemas.telemetry import (
    DomainType,
    EventRecord,
    NodeRole,
    VariableMetadata,
)


def _cloud_step(
    step: int,
    history: list[dict[str, float]],
    rng: np.random.Generator,
    interventions: dict[str, float],
    events: list[str],
) -> dict[str, float]:
    """Structural equations for microservice retry storm and DB lock outage."""
    surge = 1.0 if step >= 250 else 0.0
    incoming_rps = float(
        interventions["incoming_rps"]
        if "incoming_rps" in interventions
        else 1200.0 + 180.0 * np.sin(step / 24.0) + 520.0 * surge + rng.normal(0.0, 35.0)
    )

    cache_ttl_churn = float(
        interventions["cache_eviction_rate"]
        if "cache_eviction_rate" in interventions
        else 14.0 + 0.014 * (incoming_rps - 1200.0) + rng.normal(0.0, 0.9)
    )
    if "cache_eviction_rate" not in interventions and "cache_flush_deploy" in events:
        cache_ttl_churn += 9.5

    db_pool = float(
        interventions["db_connection_pool"]
        if "db_connection_pool" in interventions
        else 64.0 - 0.012 * (incoming_rps - 1200.0) + rng.normal(0.0, 1.5)
    )

    prev_churn = history[-1]["cache_eviction_rate"] if history else cache_ttl_churn
    prev_pool = history[-1]["db_connection_pool"] if history else db_pool

    db_lock_wait = float(
        interventions["db_lock_wait_ms"]
        if "db_lock_wait_ms" in interventions
        else 18.0
        + 2.4 * (prev_churn - 14.0)
        + 1.2 * (cache_ttl_churn - 14.0)
        - 1.1 * (prev_pool - 64.0)
        + rng.normal(0.0, 2.5)
    )

    prev_lock = history[-1]["db_lock_wait_ms"] if history else db_lock_wait
    retry_amp = float(
        interventions["retry_amplification"]
        if "retry_amplification" in interventions
        else 1.05 + 0.025 * max(0.0, prev_lock - 18.0) + rng.normal(0.0, 0.05)
    )

    p99_latency = float(
        interventions["api_p99_latency_ms"]
        if "api_p99_latency_ms" in interventions
        else 95.0 + 4.8 * (db_lock_wait - 18.0) + 140.0 * (retry_amp - 1.05) + rng.normal(0.0, 8.0)
    )

    # Spurious Proxy: log buffer fills up under traffic & high latency, not a cause of outage
    log_buffer = float(
        interventions["log_buffer_pct"]
        if "log_buffer_pct" in interventions
        else 32.0
        + 0.032 * (incoming_rps - 1200.0)
        + 0.16 * (p99_latency - 95.0)
        + rng.normal(0.0, 1.8)
    )

    outage_logit = (
        -3.2
        + 0.028 * (p99_latency - 135.0)
        + 2.1 * (retry_amp - 1.25)
        + 0.0012 * (incoming_rps - 1200.0)
    )
    outage_prob = float(
        interventions["service_outage_prob"]
        if "service_outage_prob" in interventions
        else _sigmoid(outage_logit)
    )

    return {
        "incoming_rps": round(incoming_rps, 2),
        "cache_eviction_rate": round(cache_ttl_churn, 3),
        "db_connection_pool": round(db_pool, 2),
        "db_lock_wait_ms": round(db_lock_wait, 3),
        "retry_amplification": round(retry_amp, 4),
        "api_p99_latency_ms": round(p99_latency, 2),
        "log_buffer_pct": round(log_buffer, 2),
        "service_outage_prob": round(outage_prob, 4),
    }


def _cloud_events(step: int) -> list[EventRecord]:
    if step in (110, 265):
        return [
            EventRecord(
                step=step,
                timestamp="",
                event_type="cache_flush_deploy",
                target_node="cache_eviction_rate",
                magnitude=9.5,
                description="Canary config rollout invalidated Redis hot keys",
            )
        ]
    return []


def _energy_step(
    step: int,
    history: list[dict[str, float]],
    rng: np.random.Generator,
    interventions: dict[str, float],
    events: list[str],
) -> dict[str, float]:
    """Structural equations for smart microgrid voltage sag and trip risk."""
    peak_hour = 1.0 if step >= 255 else 0.0
    grid_demand = float(
        interventions["grid_demand_mw"]
        if "grid_demand_mw" in interventions
        else 42.0 + 5.5 * np.sin(step / 28.0) + 14.0 * peak_hour + rng.normal(0.0, 1.1)
    )

    discharge_cap = float(
        interventions["battery_discharge_cap_pct"]
        if "battery_discharge_cap_pct" in interventions
        else 68.0 - 0.85 * (grid_demand - 42.0) + rng.normal(0.0, 1.4)
    )
    if "battery_discharge_cap_pct" not in interventions and "inverter_derate" in events:
        discharge_cap -= 14.0

    reactive_setpoint = float(
        interventions["inverter_reactive_setpoint"]
        if "inverter_reactive_setpoint" in interventions
        else 18.0 + 0.5 * (grid_demand - 42.0) + rng.normal(0.0, 0.8)
    )

    prev_cap = history[-1]["battery_discharge_cap_pct"] if history else discharge_cap
    prev_react = history[-1]["inverter_reactive_setpoint"] if history else reactive_setpoint

    voltage_dev = float(
        interventions["bus_voltage_deviation"]
        if "bus_voltage_deviation" in interventions
        else 2.2
        - 0.16 * (prev_cap - 68.0)
        - 0.11 * (discharge_cap - 68.0)
        + 0.14 * (prev_react - 18.0)
        + rng.normal(0.0, 0.35)
    )

    prev_vdev = history[-1]["bus_voltage_deviation"] if history else voltage_dev
    thermal_load = float(
        interventions["transformer_thermal_load"]
        if "transformer_thermal_load" in interventions
        else 64.0
        + 3.2 * (prev_vdev - 2.2)
        + 0.85 * (grid_demand - 42.0)
        + rng.normal(0.0, 1.0)
    )

    # Spurious Proxy: telemetry harmonic meter correlates strongly with voltage + demand
    harmonic_thd = float(
        interventions["harmonic_distortion_thd"]
        if "harmonic_distortion_thd" in interventions
        else 3.1 + 0.18 * (grid_demand - 42.0) + 0.42 * (voltage_dev - 2.2) + rng.normal(0.0, 0.15)
    )

    trip_logit = (
        -3.0
        + 0.14 * (thermal_load - 72.0)
        + 0.55 * (voltage_dev - 3.6)
        + 0.04 * (grid_demand - 42.0)
    )
    trip_prob = float(
        interventions["grid_trip_prob"]
        if "grid_trip_prob" in interventions
        else _sigmoid(trip_logit)
    )

    return {
        "grid_demand_mw": round(grid_demand, 3),
        "battery_discharge_cap_pct": round(discharge_cap, 3),
        "inverter_reactive_setpoint": round(reactive_setpoint, 3),
        "bus_voltage_deviation": round(voltage_dev, 3),
        "transformer_thermal_load": round(thermal_load, 3),
        "harmonic_distortion_thd": round(harmonic_thd, 3),
        "grid_trip_prob": round(trip_prob, 4),
    }


def _energy_events(step: int) -> list[EventRecord]:
    if step in (135, 275):
        return [
            EventRecord(
                step=step,
                timestamp="",
                event_type="inverter_derate",
                target_node="battery_discharge_cap_pct",
                magnitude=-14.0,
                description="BESS inverter entered conservative discharge derating mode",
            )
        ]
    return []


CLOUD_SCENARIO = register_scenario(
    ScenarioDefinition(
        dataset_id="cloud_microservices",
        domain=DomainType.CLOUD,
        title="Cloud Microservices Latency & Retry Twin",
        description=(
            "Distributed API gateway & Postgres cluster where cache churn causes DB lock "
            "storms while log buffer usage acts as a deceptive proxy."
        ),
        target_node="service_outage_prob",
        variables=[
            VariableMetadata(
                name="incoming_rps",
                label="Incoming Traffic",
                unit="req/s",
                controllable=False,
                true_role=NodeRole.CONFOUNDER,
                description="External user request volume (uncontrollable).",
            ),
            VariableMetadata(
                name="cache_eviction_rate",
                label="Cache Eviction Rate",
                unit="%/min",
                controllable=True,
                min_bound=2.0,
                max_bound=40.0,
                intervention_cost=1.0,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable Redis TTL/eviction aggressiveness.",
            ),
            VariableMetadata(
                name="db_connection_pool",
                label="DB Connection Pool",
                unit="conns",
                controllable=True,
                min_bound=20.0,
                max_bound=120.0,
                intervention_cost=1.2,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable Postgres worker connection limit.",
            ),
            VariableMetadata(
                name="db_lock_wait_ms",
                label="DB Lock Wait",
                unit="ms",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Database row contention induced by cache misses.",
            ),
            VariableMetadata(
                name="retry_amplification",
                label="Retry Amplification",
                unit="x",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Client retry multiplier triggered by lock stalls.",
            ),
            VariableMetadata(
                name="api_p99_latency_ms",
                label="API p99 Latency",
                unit="ms",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Tail request latency prior to circuit-breaker trip.",
            ),
            VariableMetadata(
                name="log_buffer_pct",
                label="Log Buffer Usage (Proxy)",
                unit="%",
                controllable=True,
                min_bound=10.0,
                max_bound=95.0,
                intervention_cost=0.7,
                true_role=NodeRole.SPURIOUS_PROXY,
                description="Observability buffer filling alongside traffic & latency.",
            ),
            VariableMetadata(
                name="service_outage_prob",
                label="Service Outage Risk",
                unit="prob",
                controllable=False,
                min_bound=0.0,
                max_bound=1.0,
                true_role=NodeRole.TARGET,
                description="Probability of cascading 503 outage.",
            ),
        ],
        ground_truth_edges=[
            {"source": "incoming_rps", "target": "cache_eviction_rate", "lag": 0},
            {"source": "incoming_rps", "target": "db_connection_pool", "lag": 0},
            {"source": "incoming_rps", "target": "log_buffer_pct", "lag": 0},
            {"source": "incoming_rps", "target": "service_outage_prob", "lag": 0},
            {"source": "cache_eviction_rate", "target": "db_lock_wait_ms", "lag": 1},
            {"source": "db_connection_pool", "target": "db_lock_wait_ms", "lag": 1},
            {"source": "db_lock_wait_ms", "target": "retry_amplification", "lag": 1},
            {"source": "db_lock_wait_ms", "target": "api_p99_latency_ms", "lag": 0},
            {"source": "retry_amplification", "target": "api_p99_latency_ms", "lag": 0},
            {"source": "api_p99_latency_ms", "target": "log_buffer_pct", "lag": 0},
            {"source": "api_p99_latency_ms", "target": "service_outage_prob", "lag": 0},
            {"source": "retry_amplification", "target": "service_outage_prob", "lag": 0},
        ],
        step_fn=_cloud_step,
        event_schedule_fn=_cloud_events,
    )
)

ENERGY_SCENARIO = register_scenario(
    ScenarioDefinition(
        dataset_id="energy_microgrid",
        domain=DomainType.ENERGY,
        title="Smart Energy Microgrid Stability Twin",
        description=(
            "Grid-tied BESS & transformer substation where discharge limits cause bus "
            "voltage sag while harmonic THD gauge acts as a spurious proxy."
        ),
        target_node="grid_trip_prob",
        variables=[
            VariableMetadata(
                name="grid_demand_mw",
                label="Grid Load Demand",
                unit="MW",
                controllable=False,
                true_role=NodeRole.CONFOUNDER,
                description="Regional feeder demand profile (uncontrollable).",
            ),
            VariableMetadata(
                name="battery_discharge_cap_pct",
                label="BESS Discharge Cap",
                unit="%",
                controllable=True,
                min_bound=25.0,
                max_bound=95.0,
                intervention_cost=1.0,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable battery inverter peak-shaving allowance.",
            ),
            VariableMetadata(
                name="inverter_reactive_setpoint",
                label="Reactive Power Setpoint",
                unit="MVAr",
                controllable=True,
                min_bound=5.0,
                max_bound=35.0,
                intervention_cost=1.1,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable reactive VAR compensation target.",
            ),
            VariableMetadata(
                name="bus_voltage_deviation",
                label="Bus Voltage Deviation",
                unit="%",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Substation bus voltage sag magnitude.",
            ),
            VariableMetadata(
                name="transformer_thermal_load",
                label="Transformer Thermal Load",
                unit="°C",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Step-up transformer hotspot temperature.",
            ),
            VariableMetadata(
                name="harmonic_distortion_thd",
                label="Harmonic Distortion (Proxy)",
                unit="%",
                controllable=True,
                min_bound=1.0,
                max_bound=12.0,
                intervention_cost=0.8,
                true_role=NodeRole.SPURIOUS_PROXY,
                description="Filter monitor strongly correlated with grid stress but non-causal.",
            ),
            VariableMetadata(
                name="grid_trip_prob",
                label="Feeder Trip Risk",
                unit="prob",
                controllable=False,
                min_bound=0.0,
                max_bound=1.0,
                true_role=NodeRole.TARGET,
                description="Probability of protective relay blackout trip.",
            ),
        ],
        ground_truth_edges=[
            {"source": "grid_demand_mw", "target": "battery_discharge_cap_pct", "lag": 0},
            {"source": "grid_demand_mw", "target": "inverter_reactive_setpoint", "lag": 0},
            {"source": "grid_demand_mw", "target": "transformer_thermal_load", "lag": 0},
            {"source": "grid_demand_mw", "target": "harmonic_distortion_thd", "lag": 0},
            {"source": "grid_demand_mw", "target": "grid_trip_prob", "lag": 0},
            {"source": "battery_discharge_cap_pct", "target": "bus_voltage_deviation", "lag": 1},
            {"source": "inverter_reactive_setpoint", "target": "bus_voltage_deviation", "lag": 1},
            {"source": "bus_voltage_deviation", "target": "transformer_thermal_load", "lag": 1},
            {"source": "bus_voltage_deviation", "target": "harmonic_distortion_thd", "lag": 0},
            {"source": "bus_voltage_deviation", "target": "grid_trip_prob", "lag": 0},
            {"source": "transformer_thermal_load", "target": "grid_trip_prob", "lag": 0},
        ],
        step_fn=_energy_step,
        event_schedule_fn=_energy_events,
    )
)
