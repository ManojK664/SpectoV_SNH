"""Causal discovery, structural causal modeling, and baseline comparison modules."""

from causaltwin.causal.discovery import (
    discover_causal_graph,
    estimate_lagged_granger_edges,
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
    "PreparedTelemetry",
    "build_lagged_feature_matrix",
    "check_stationarity_flags",
    "compute_lagged_cross_correlation",
    "discover_causal_graph",
    "estimate_lagged_granger_edges",
    "prepare_causal_inputs",
    "standardize_dataframe",
]
