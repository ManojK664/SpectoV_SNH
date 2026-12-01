"""Smart Manufacturing CNC Spindle & Bearing Digital Twin scenario."""

import numpy as np

from causaltwin.data.generator import ScenarioDefinition, _sigmoid, register_scenario
from causaltwin.schemas.telemetry import (
    DomainType,
    EventRecord,
    NodeRole,
    VariableMetadata,
)


def _manufacturing_step(
    step: int,
    history: list[dict[str, float]],
    rng: np.random.Generator,
    interventions: dict[str, float],
    events: list[str],
) -> dict[str, float]:
    """Structural equations for CNC spindle wear and bearing failure."""
    # Exogenous factory demand regime (rises sharply after step 260)
    regime_boost = 0.95 if step >= 260 else 0.0
    batch_load = float(
        interventions["order_batch_load"]
        if "order_batch_load" in interventions
        else 60.0 + 10.0 * np.sin(step / 30.0) + 22.0 * regime_boost + rng.normal(0.0, 2.0)
    )

    feed_rate = float(
        interventions["spindle_feed_rate"]
        if "spindle_feed_rate" in interventions
        else 110.0 + 0.45 * (batch_load - 60.0) + rng.normal(0.0, 2.2)
    )
    if "spindle_feed_rate" not in interventions and "tool_wear_event" in events:
        feed_rate += 12.0

    lube_pressure = float(
        interventions["lubrication_pressure"]
        if "lubrication_pressure" in interventions
        else 4.2 - 0.015 * (batch_load - 60.0) + rng.normal(0.0, 0.12)
    )
    if "lubrication_pressure" not in interventions and "lube_drop" in events:
        lube_pressure -= 0.9

    prev_feed = history[-1]["spindle_feed_rate"] if history else feed_rate
    prev_lube = history[-1]["lubrication_pressure"] if history else lube_pressure

    friction = float(
        interventions["tool_friction"]
        if "tool_friction" in interventions
        else 18.0
        + 0.42 * (prev_feed - 110.0)
        + 0.18 * (feed_rate - 110.0)
        - 3.2 * (prev_lube - 4.2)
        + rng.normal(0.0, 0.9)
    )

    prev_friction = history[-1]["tool_friction"] if history else friction
    bearing_temp = float(
        interventions["bearing_temp"]
        if "bearing_temp" in interventions
        else 58.0 + 0.85 * (prev_friction - 18.0) + 0.40 * (friction - 18.0) + rng.normal(0.0, 1.1)
    )

    vibration = float(
        interventions["spindle_vibration"]
        if "spindle_vibration" in interventions
        else 1.4 + 0.12 * (friction - 18.0) + 0.09 * (bearing_temp - 58.0) + rng.normal(0.0, 0.14)
    )

    # Spurious Proxy: Cooling fan RPM spins up due to batch_load + bearing_temp
    # Highly correlated with failure, yet intervening on fan RPM barely affects failure!
    cooling_fan = float(
        interventions["cooling_fan_rpm"]
        if "cooling_fan_rpm" in interventions
        else 1800.0
        + 16.0 * (batch_load - 60.0)
        + 24.0 * (bearing_temp - 58.0)
        + rng.normal(0.0, 25.0)
    )

    failure_logit = (
        -3.1
        + 0.19 * (bearing_temp - 62.0)
        + 0.95 * (vibration - 2.1)
        + 0.03 * (batch_load - 60.0)
        - 0.0004 * (cooling_fan - 1800.0)
    )
    failure_prob = float(
        interventions["bearing_failure_prob"]
        if "bearing_failure_prob" in interventions
        else _sigmoid(failure_logit)
    )

    return {
        "order_batch_load": round(batch_load, 3),
        "spindle_feed_rate": round(feed_rate, 3),
        "lubrication_pressure": round(lube_pressure, 3),
        "tool_friction": round(friction, 3),
        "bearing_temp": round(bearing_temp, 3),
        "spindle_vibration": round(vibration, 3),
        "cooling_fan_rpm": round(cooling_fan, 3),
        "bearing_failure_prob": round(failure_prob, 4),
    }


def _manufacturing_events(step: int) -> list[EventRecord]:
    events: list[EventRecord] = []
    if step in (120, 270):
        events.append(
            EventRecord(
                step=step,
                timestamp="",
                event_type="tool_wear_event",
                target_node="spindle_feed_rate",
                magnitude=12.0,
                description="High-resistance alloy batch increased effective feed stress",
            )
        )
    if step in (190, 310):
        events.append(
            EventRecord(
                step=step,
                timestamp="",
                event_type="lube_drop",
                target_node="lubrication_pressure",
                magnitude=-0.9,
                description="Transient oil line pressure drop",
            )
        )
    return events


MANUFACTURING_SCENARIO = register_scenario(
    ScenarioDefinition(
        dataset_id="smart_manufacturing",
        domain=DomainType.MANUFACTURING,
        title="Smart CNC Spindle & Bearing Twin",
        description=(
            "High-speed CNC milling cell where demand surges drive both feed stress "
            "and a spurious cooling fan proxy."
        ),
        target_node="bearing_failure_prob",
        variables=[
            VariableMetadata(
                name="order_batch_load",
                label="Order Batch Load",
                unit="units/hr",
                controllable=False,
                true_role=NodeRole.CONFOUNDER,
                description="Exogenous production schedule load (uncontrollable).",
            ),
            VariableMetadata(
                name="spindle_feed_rate",
                label="Spindle Feed Rate",
                unit="mm/min",
                controllable=True,
                min_bound=80.0,
                max_bound=150.0,
                intervention_cost=1.0,
                true_role=NodeRole.ROOT_CAUSE,
                description="Primary controllable machining feed velocity.",
            ),
            VariableMetadata(
                name="lubrication_pressure",
                label="Lubrication Pressure",
                unit="bar",
                controllable=True,
                min_bound=2.5,
                max_bound=6.0,
                intervention_cost=1.3,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable oil-mist bearing lubrication pressure.",
            ),
            VariableMetadata(
                name="tool_friction",
                label="Tool Torque Friction",
                unit="N·m",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Mechanical resistance induced by feed rate & lubrication.",
            ),
            VariableMetadata(
                name="bearing_temp",
                label="Bearing Temperature",
                unit="°C",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Thermal stress at spindle bearing housing.",
            ),
            VariableMetadata(
                name="spindle_vibration",
                label="Spindle Vibration",
                unit="mm/s",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="High-frequency harmonic oscillation prior to spalling.",
            ),
            VariableMetadata(
                name="cooling_fan_rpm",
                label="Cooling Fan RPM (Proxy)",
                unit="rpm",
                controllable=True,
                min_bound=1200.0,
                max_bound=3000.0,
                intervention_cost=0.8,
                true_role=NodeRole.SPURIOUS_PROXY,
                description=(
                    "Auto-regulated fan speed strongly correlated with failures "
                    "but causally ineffective."
                ),
            ),
            VariableMetadata(
                name="bearing_failure_prob",
                label="Bearing Failure Risk",
                unit="prob",
                controllable=False,
                min_bound=0.0,
                max_bound=1.0,
                true_role=NodeRole.TARGET,
                description="Predicted probability of imminent bearing seizure.",
            ),
        ],
        ground_truth_edges=[
            {"source": "order_batch_load", "target": "spindle_feed_rate", "lag": 0},
            {"source": "order_batch_load", "target": "lubrication_pressure", "lag": 0},
            {"source": "order_batch_load", "target": "cooling_fan_rpm", "lag": 0},
            {"source": "order_batch_load", "target": "bearing_failure_prob", "lag": 0},
            {"source": "spindle_feed_rate", "target": "tool_friction", "lag": 1},
            {"source": "lubrication_pressure", "target": "tool_friction", "lag": 1},
            {"source": "tool_friction", "target": "bearing_temp", "lag": 1},
            {"source": "tool_friction", "target": "spindle_vibration", "lag": 0},
            {"source": "bearing_temp", "target": "spindle_vibration", "lag": 0},
            {"source": "bearing_temp", "target": "cooling_fan_rpm", "lag": 0},
            {"source": "bearing_temp", "target": "bearing_failure_prob", "lag": 0},
            {"source": "spindle_vibration", "target": "bearing_failure_prob", "lag": 0},
            {"source": "cooling_fan_rpm", "target": "bearing_failure_prob", "lag": 0},
        ],
        step_fn=_manufacturing_step,
        event_schedule_fn=_manufacturing_events,
    )
)
