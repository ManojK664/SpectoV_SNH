"""Ground-truth Structural Causal Model (SCM) simulators for multi-domain evaluation.

Each scenario embeds:
- True controllable root causes with time-lagged downstream propagation
- Physical/logical mediators linking root causes to system failure
- A high-correlation spurious proxy driven by a shared confounder or downstream symptom,
  where do(proxy = x) produces negligible failure reduction.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from causaltwin.schemas.telemetry import (
    DomainType,
    EventRecord,
    NodeRole,
    SystemDataset,
    TelemetryRow,
    VariableMetadata,
)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


@dataclass(frozen=True)
class ScenarioDefinition:
    """Specification of a ground-truth dynamic SCM scenario."""

    dataset_id: str
    domain: DomainType
    title: str
    description: str
    target_node: str
    variables: list[VariableMetadata]
    ground_truth_edges: list[dict[str, Any]]
    step_fn: Callable[
        [int, list[dict[str, float]], np.random.Generator, dict[str, float], list[str]],
        dict[str, float],
    ]
    event_schedule_fn: Callable[[int], list[EventRecord]]


_SCENARIO_REGISTRY: dict[str, ScenarioDefinition] = {}


def register_scenario(spec: ScenarioDefinition) -> ScenarioDefinition:
    """Register a ground-truth SCM scenario by dataset_id."""
    _SCENARIO_REGISTRY[spec.dataset_id] = spec
    return spec


def list_scenarios() -> list[ScenarioDefinition]:
    """Return all registered ground-truth scenarios."""
    return list(_SCENARIO_REGISTRY.values())


def get_scenario(dataset_id: str) -> ScenarioDefinition:
    """Look up a registered scenario or raise KeyError."""
    if dataset_id not in _SCENARIO_REGISTRY:
        available = ", ".join(sorted(_SCENARIO_REGISTRY.keys()))
        raise KeyError(f"Unknown scenario '{dataset_id}'. Available: [{available}]")
    return _SCENARIO_REGISTRY[dataset_id]


def simulate_scenario(
    dataset_id: str,
    n_steps: int = 400,
    seed: int = 42,
    interventions: dict[str, float] | None = None,
    intervene_from_step: int = 0,
) -> SystemDataset:
    """Run forward SCM simulation, optionally applying do(X=x) graph surgery."""
    spec = get_scenario(dataset_id)
    rng = np.random.default_rng(seed)
    active_interventions = interventions or {}

    start_time = datetime(2026, 12, 1, 8, 0, 0, tzinfo=UTC)
    history: list[dict[str, float]] = []
    rows: list[TelemetryRow] = []
    events: list[EventRecord] = []

    for step in range(n_steps):
        ts = (start_time + timedelta(minutes=step)).isoformat()
        step_events = spec.event_schedule_fn(step)
        for ev in step_events:
            events.append(
                EventRecord(
                    step=step,
                    timestamp=ts,
                    event_type=ev.event_type,
                    target_node=ev.target_node,
                    magnitude=ev.magnitude,
                    description=ev.description,
                )
            )
        event_names = [ev.event_type for ev in step_events]
        step_do = active_interventions if step >= intervene_from_step else {}

        state = spec.step_fn(step, history, rng, step_do, event_names)
        history.append(state)

        failure_val = float(np.clip(state.get(spec.target_node, 0.0), 0.0, 1.0))
        rows.append(
            TelemetryRow(
                step=step,
                timestamp=ts,
                values=state,
                failure_prob=failure_val,
                events=event_names,
            )
        )

    return SystemDataset(
        dataset_id=spec.dataset_id,
        domain=spec.domain,
        title=spec.title,
        description=spec.description,
        target_node=spec.target_node,
        variables=spec.variables,
        rows=rows,
        events=events,
        ground_truth_edges=spec.ground_truth_edges,
    )


def _baseline_demo_step(
    step: int,
    history: list[dict[str, float]],
    rng: np.random.Generator,
    interventions: dict[str, float],
    events: list[str],
) -> dict[str, float]:
    """Minimal canonical SCM proving confounder vs controllable root cause."""
    confounder = float(1.0 + 0.35 * np.sin(step / 25.0) + rng.normal(0.0, 0.08))
    if step >= 250:
        confounder += 0.65

    root_x = float(interventions["root_input"]) if "root_input" in interventions else float(
        50.0 + 6.0 * (confounder - 1.0) + rng.normal(0.0, 1.2)
    )
    if "root_input" not in interventions and "load_spike" in events:
        root_x += 9.0

    prev_root = history[-1]["root_input"] if history else root_x
    mediator = float(
        interventions["mediator_temp"]
        if "mediator_temp" in interventions
        else 35.0 + 0.55 * (root_x - 50.0) + 0.35 * (prev_root - 50.0) + rng.normal(0.0, 0.6)
    )

    # Spurious proxy is driven by confounder + mediator symptom, NOT a cause of failure
    proxy = float(
        interventions["spurious_gauge"]
        if "spurious_gauge" in interventions
        else 100.0 + 28.0 * (confounder - 1.0) + 1.4 * (mediator - 35.0) + rng.normal(0.0, 1.0)
    )

    failure_prob = float(
        interventions["failure_risk"]
        if "failure_risk" in interventions
        else _sigmoid(-2.4 + 0.48 * (mediator - 35.0) + 0.55 * (confounder - 1.0))
    )

    return {
        "ambient_load": round(confounder, 4),
        "root_input": round(root_x, 4),
        "mediator_temp": round(mediator, 4),
        "spurious_gauge": round(proxy, 4),
        "failure_risk": round(failure_prob, 4),
    }


register_scenario(
    ScenarioDefinition(
        dataset_id="canonical_scm",
        domain=DomainType.CUSTOM,
        title="Canonical Confounded SCM",
        description=(
            "Minimal ground-truth benchmark separating true root cause from a confounded proxy."
        ),
        target_node="failure_risk",
        variables=[
            VariableMetadata(
                name="ambient_load",
                label="Ambient Load",
                unit="idx",
                controllable=False,
                true_role=NodeRole.CONFOUNDER,
                description="Exogenous demand confounding both input and proxy gauge.",
            ),
            VariableMetadata(
                name="root_input",
                label="Root Input Rate",
                unit="%",
                controllable=True,
                min_bound=30.0,
                max_bound=80.0,
                intervention_cost=1.0,
                true_role=NodeRole.ROOT_CAUSE,
                description="Controllable upstream operational parameter.",
            ),
            VariableMetadata(
                name="mediator_temp",
                label="Core Temperature",
                unit="°C",
                controllable=False,
                true_role=NodeRole.MEDIATOR,
                description="Physical mediator reacting to root input with lag 1.",
            ),
            VariableMetadata(
                name="spurious_gauge",
                label="Exhaust Gauge (Proxy)",
                unit="rpm",
                controllable=True,
                min_bound=60.0,
                max_bound=180.0,
                intervention_cost=1.0,
                true_role=NodeRole.SPURIOUS_PROXY,
                description=(
                    "Highly correlated proxy gauge with zero causal effect on failure."
                ),
            ),
            VariableMetadata(
                name="failure_risk",
                label="System Failure Risk",
                unit="prob",
                controllable=False,
                min_bound=0.0,
                max_bound=1.0,
                true_role=NodeRole.TARGET,
                description="Probability of system fault.",
            ),
        ],
        ground_truth_edges=[
            {"source": "ambient_load", "target": "root_input", "lag": 0},
            {"source": "ambient_load", "target": "spurious_gauge", "lag": 0},
            {"source": "ambient_load", "target": "failure_risk", "lag": 0},
            {"source": "root_input", "target": "mediator_temp", "lag": 1},
            {"source": "mediator_temp", "target": "spurious_gauge", "lag": 0},
            {"source": "mediator_temp", "target": "failure_risk", "lag": 0},
        ],
        step_fn=_baseline_demo_step,
        event_schedule_fn=lambda step: (
            [
                EventRecord(
                    step=step,
                    timestamp="",
                    event_type="load_spike",
                    target_node="root_input",
                    magnitude=9.0,
                    description="Sudden upstream demand surge",
                )
            ]
            if step in (140, 280)
            else []
        ),
    )
)
