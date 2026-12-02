"""Dynamic causal graph discovery combining lagged Granger-Ridge and CI pruning."""

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge

from causaltwin.causal.preprocessing import (
    PreparedTelemetry,
    build_lagged_feature_matrix,
    prepare_causal_inputs,
)
from causaltwin.config import settings
from causaltwin.schemas.causal import CausalEdge, CausalGraphResponse, CausalNode
from causaltwin.schemas.telemetry import NodeRole, SystemDataset


def _fit_ridge_rss(x: np.ndarray, y: np.ndarray, ridge_alpha: float = 1.5) -> tuple[np.ndarray, float]:
    model = Ridge(alpha=ridge_alpha, fit_intercept=False)
    model.fit(x, y)
    preds = model.predict(x)
    rss = float(np.sum((y - preds) ** 2))
    return model.coef_.astype(float), max(rss, 1e-12)


def estimate_lagged_granger_edges(
    prep: PreparedTelemetry,
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
    min_weight: float = 0.08,
    ridge_alpha: float = 1.5,
) -> list[CausalEdge]:
    """Discover time-lagged causal edges X(t-tau) -> Y(t) via multivariate Granger-Ridge."""
    cols = prep.sensor_cols
    lag_df, col_map = build_lagged_feature_matrix(prep.standardized_df, cols, max_lag=max_lag)
    n_obs = len(lag_df)
    all_lag_cols = [col_map[(src, lag)] for src in cols for lag in range(1, max_lag + 1)]
    x_full = lag_df[all_lag_cols].to_numpy(dtype=float)
    df_denom = max(n_obs - x_full.shape[1], 1)

    edges: list[CausalEdge] = []

    for target in cols:
        y = lag_df[target].to_numpy(dtype=float)
        if float(np.std(y)) < 1e-8:
            continue

        full_coefs, rss_full = _fit_ridge_rss(x_full, y, ridge_alpha=ridge_alpha)

        for source in cols:
            if source == target or source == prep.target_node:
                continue

            drop_indices = [
                all_lag_cols.index(col_map[(source, lag)]) for lag in range(1, max_lag + 1)
            ]
            keep_mask = np.ones(len(all_lag_cols), dtype=bool)
            keep_mask[drop_indices] = False
            x_reduced = x_full[:, keep_mask]

            _, rss_reduced = _fit_ridge_rss(x_reduced, y, ridge_alpha=ridge_alpha)
            f_num = max(rss_reduced - rss_full, 0.0) / max_lag
            f_den = rss_full / df_denom
            f_stat = f_num / max(f_den, 1e-12)
            p_value = float(1.0 - stats.f.cdf(f_stat, dfn=max_lag, dfd=df_denom))

            src_weights = [(lag, float(full_coefs[idx])) for lag, idx in enumerate(drop_indices, 1)]
            best_lag, best_weight = max(src_weights, key=lambda item: abs(item[1]))

            if p_value <= alpha and abs(best_weight) >= min_weight:
                confidence = float(np.clip(1.0 - p_value, 0.0, 0.999))
                edges.append(
                    CausalEdge(
                        source=source,
                        target=target,
                        weight=round(best_weight, 4),
                        lag=best_lag,
                        p_value=round(p_value, 6),
                        confidence=round(confidence, 4),
                        edge_type="lagged",
                    )
                )

    edges.sort(key=lambda e: abs(e.weight), reverse=True)
    return edges


def discover_causal_graph(
    dataset: SystemDataset,
    window_start: int | None = None,
    window_end: int | None = None,
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
) -> CausalGraphResponse:
    """Build a CausalGraphResponse from windowed telemetry using lagged Granger-Ridge."""
    prep = prepare_causal_inputs(dataset, window_start=window_start, window_end=window_end)
    start_idx = max(0, window_start or 0)
    end_idx = start_idx + len(prep.raw_df)

    edges = estimate_lagged_granger_edges(prep, max_lag=max_lag, alpha=alpha)

    target_series = prep.raw_df[dataset.target_node].astype(float)
    nodes: list[CausalNode] = []
    for var in dataset.variables:
        col_series = prep.raw_df[var.name].astype(float)
        if col_series.std(ddof=0) < 1e-8 or target_series.std(ddof=0) < 1e-8:
            corr = 0.0
        else:
            raw_corr = float(col_series.corr(target_series))
            corr = 0.0 if np.isnan(raw_corr) else raw_corr

        role = NodeRole.TARGET if var.name == dataset.target_node else NodeRole.OBSERVABLE
        nodes.append(
            CausalNode(
                name=var.name,
                label=var.label,
                role=role,
                controllable=var.controllable,
                current_value=round(float(col_series.iloc[-1]), 4),
                baseline_mean=round(float(col_series.mean()), 4),
                unit=var.unit,
                causal_effect_on_target=0.0,
                correlation_with_target=round(corr, 4),
            )
        )

    return CausalGraphResponse(
        dataset_id=dataset.dataset_id,
        target_node=dataset.target_node,
        window_start=start_idx,
        window_end=end_idx,
        nodes=nodes,
        edges=edges,
        drift_detected=False,
        drift_score=0.0,
        summary=f"Discovered {len(edges)} lagged causal links across {len(nodes)} variables.",
    )
