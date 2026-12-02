"""Causal discovery, structural causal modeling, and baseline comparison modules."""

from causaltwin.causal.baseline import CorrelationalBaseline, CorrelationalFeatureRank
from causaltwin.causal.discovery import (
    classify_node_roles_and_effects,
    compute_graph_drift,
    discover_causal_graph,
    discover_dynamic_causal_timeline,
    enforce_dag_acyclicity,
    estimate_lagged_granger_edges,
    partial_correlation_test,
    prune_and_discover_contemporaneous_edges,
)
from causaltwin.causal.preprocessing import (
    PreparedTelemetry,
    build_lagged_feature_matrix,
    check_stationarity_flags,
    compute_lagged_cross_correlation,
    prepare_causal_inputs,
    standardize_dataframe,
)

__all__ = [
    "CorrelationalBaseline",
    "CorrelationalFeatureRank",
    "PreparedTelemetry",
    "build_lagged_feature_matrix",
    "check_stationarity_flags",
    "classify_node_roles_and_effects",
    "compute_graph_drift",
    "compute_lagged_cross_correlation",
    "discover_causal_graph",
    "discover_dynamic_causal_timeline",
    "enforce_dag_acyclicity",
    "estimate_lagged_granger_edges",
    "partial_correlation_test",
    "prepare_causal_inputs",
    "prune_and_discover_contemporaneous_edges",
    "standardize_dataframe",
]
