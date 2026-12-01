"""Data simulation and heterogeneous ingestion modules for CausalTwin."""

from causaltwin.data import scenarios_cloud_energy, scenarios_manufacturing  # noqa: F401
from causaltwin.data.generator import (
    ScenarioDefinition,
    get_scenario,
    list_scenarios,
    simulate_scenario,
)
from causaltwin.data.ingestion import (
    align_heterogeneous_streams,
    dataset_to_dataframe,
    summarize_dataset,
)
from causaltwin.data.loader import load_custom_csv, load_custom_json

__all__ = [
    "ScenarioDefinition",
    "align_heterogeneous_streams",
    "dataset_to_dataframe",
    "get_scenario",
    "list_scenarios",
    "load_custom_csv",
    "load_custom_json",
    "simulate_scenario",
    "summarize_dataset",
]
