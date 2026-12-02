"""Time-series preprocessing, stationarity diagnostics, and lag matrix construction."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.data.ingestion import dataset_to_dataframe
from causaltwin.schemas.telemetry import SystemDataset


@dataclass(frozen=True)
class PreparedTelemetry:
    """Standardized, windowed, and lag-indexed data ready for causal discovery."""

    raw_df: pd.DataFrame
    standardized_df: pd.DataFrame
    means: dict[str, float]
    stds: dict[str, float]
    sensor_cols: list[str]
    target_node: str
    stationary_flags: dict[str, bool]


def check_stationarity_flags(df: pd.DataFrame, cols: list[str]) -> dict[str, bool]:
    """Check split-half mean & variance stability for each telemetry channel."""
    flags: dict[str, bool] = {}
    n = len(df)
    half = max(n // 2, 1)

    for col in cols:
        series = df[col].astype(float).to_numpy()
        overall_std = float(np.std(series))
        if overall_std < 1e-8 or n < 12:
            flags[col] = True
            continue

        first_half = series[:half]
        second_half = series[half:]
        mean_shift = abs(float(np.mean(second_half) - np.mean(first_half))) / overall_std
        var1 = float(np.var(first_half)) + 1e-8
        var2 = float(np.var(second_half)) + 1e-8
        var_ratio = max(var1 / var2, var2 / var1)
        flags[col] = bool(mean_shift < 1.25 and var_ratio < 3.0)

    return flags


def standardize_dataframe(
    df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Z-score standardize selected numeric columns while guarding constant channels."""
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    scaled = df[cols].astype(float).copy()

    for col in cols:
        mu = float(scaled[col].mean())
        sigma = float(scaled[col].std(ddof=0))
        safe_sigma = sigma if sigma > 1e-8 else 1.0
        means[col] = mu
        stds[col] = safe_sigma
        scaled[col] = (scaled[col] - mu) / safe_sigma

    return scaled, means, stds


def build_lagged_feature_matrix(
    df: pd.DataFrame,
    cols: list[str],
    max_lag: int = 3,
) -> tuple[pd.DataFrame, dict[tuple[str, int], str]]:
    """Construct aligned contemporaneous (lag=0) and lagged (1..max_lag) columns."""
    if max_lag < 1:
        raise ValueError(f"max_lag must be >= 1, got {max_lag}")
    if len(df) <= max_lag + 5:
        raise ValueError(
            f"Need more than max_lag + 5 rows ({max_lag + 5}), got {len(df)}"
        )

    lag_frames: dict[str, pd.Series] = {}
    col_map: dict[tuple[str, int], str] = {}

    for col in cols:
        lag_frames[col] = df[col].astype(float)
        col_map[(col, 0)] = col
        for lag in range(1, max_lag + 1):
            lag_name = f"{col}__lag{lag}"
            lag_frames[lag_name] = df[col].astype(float).shift(lag)
            col_map[(col, lag)] = lag_name

    lag_df = pd.DataFrame(lag_frames, index=df.index).iloc[max_lag:].reset_index(drop=True)
    return lag_df, col_map


def compute_lagged_cross_correlation(
    df: pd.DataFrame,
    source: str,
    target: str,
    max_lag: int = 3,
) -> dict[str, Any]:
    """Compute Pearson correlation between source(t-lag) and target(t) across lags 0..max_lag."""
    if source not in df.columns or target not in df.columns:
        raise KeyError(f"Missing column(s): {source}, {target}")

    y = df[target].astype(float)
    x = df[source].astype(float)
    by_lag: dict[int, float] = {}

    for lag in range(0, max_lag + 1):
        shifted_x = x.shift(lag).iloc[lag:]
        aligned_y = y.iloc[lag:]
        if shifted_x.std(ddof=0) < 1e-8 or aligned_y.std(ddof=0) < 1e-8:
            corr = 0.0
        else:
            corr = float(shifted_x.corr(aligned_y))
            if np.isnan(corr):
                corr = 0.0
        by_lag[lag] = round(corr, 4)

    best_lag = max(by_lag, key=lambda k: abs(by_lag[k]))
    return {
        "best_lag": best_lag,
        "peak_correlation": by_lag[best_lag],
        "lag_0": by_lag[0],
        "by_lag": by_lag,
    }


def prepare_causal_inputs(
    dataset: SystemDataset,
    window_start: int | None = None,
    window_end: int | None = None,
) -> PreparedTelemetry:
    """Extract, window, diagnose stationarity, and standardize a SystemDataset."""
    full_df = dataset_to_dataframe(dataset, include_event_flags=False)
    start_idx = max(0, window_start or 0)
    end_idx = min(len(full_df), window_end) if window_end is not None else len(full_df)

    if end_idx - start_idx < 20:
        raise ValueError(
            f"Window [{start_idx}, {end_idx}) has fewer than 20 rows required for causal inference"
        )

    window_df = full_df.iloc[start_idx:end_idx].reset_index(drop=True)
    sensor_cols = [v.name for v in dataset.variables if v.name in window_df.columns]
    stationary_flags = check_stationarity_flags(window_df, sensor_cols)
    standardized_df, means, stds = standardize_dataframe(window_df, sensor_cols)

    return PreparedTelemetry(
        raw_df=window_df,
        standardized_df=standardized_df,
        means=means,
        stds=stds,
        sensor_cols=sensor_cols,
        target_node=dataset.target_node,
        stationary_flags=stationary_flags,
    )
