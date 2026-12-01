"""Data simulation and heterogeneous ingestion modules for CausalTwin."""

from causaltwin.data import scenarios_cloud_energy, scenarios_manufacturing  # noqa: F401
from causaltwin.data.generator import (
    ScenarioDefinition,
    get_scenario,
    list_scenarios,
    simulate_scenario,
)

__all__ = [
    "ScenarioDefinition",
    "get_scenario",
    "list_scenarios",
    "simulate_scenario",
]
