"""Correlational ML baseline highlighting why observational importance misleads."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from causaltwin.data.ingestion import dataset_to_dataframe
from causaltwin.schemas.causal import CausalGraphResponse, CorrelationComparisonItem
from causaltwin.schemas.telemetry import NodeRole, SystemDataset


@dataclass(frozen=True)
class CorrelationalFeatureRank:
    """Observational feature importance and correlation score for one variable."""

    variable: str
    label: str
    controllable: bool
    pearson_corr: float
    ml_importance: float
    naive_score: float
    naive_rank: int
    naive_predicted_delta: float


class CorrelationalBaseline:
    """Conventional predictive ML baseline trained without causal graph structure."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._model = RandomForestRegressor(
            n_estimators=80,
            max_depth=6,
            random_state=random_state,
        )
        self._feature_cols: list[str] = []
        self._rankings: list[CorrelationalFeatureRank] = []
        self._is_fitted = False

    def fit(self, dataset: SystemDataset) -> "CorrelationalBaseline":
        """Fit an observational failure predictor and rank features by correlation & importance."""
        df = dataset_to_dataframe(dataset, include_event_flags=False)
        target_col = dataset.target_node
        self._feature_cols = [v.name for v in dataset.variables if v.name != target_col]

        x = df[self._feature_cols].to_numpy(dtype=float)
        y = df[target_col].to_numpy(dtype=float)
        self._model.fit(x, y)

        perm = permutation_importance(
            self._model,
            x,
            y,
            n_repeats=8,
            random_state=self.random_state,
        )
        raw_imp = np.maximum(perm.importances_mean, 0.0)
        imp_sum = float(np.sum(raw_imp))
        norm_imp = raw_imp / imp_sum if imp_sum > 1e-8 else raw_imp

        latest_row = x[-1].copy()
        base_pred = float(np.clip(self._model.predict(latest_row.reshape(1, -1))[0], 0.0, 1.0))

        var_meta = {v.name: v for v in dataset.variables}
        scored: list[tuple[str, float, float, float, float]] = []

        for idx, col in enumerate(self._feature_cols):
            col_arr = df[col].to_numpy(dtype=float)
            if float(np.std(col_arr)) < 1e-8 or float(np.std(y)) < 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(col_arr, y)[0, 1])
                if np.isnan(corr):
                    corr = 0.0

            ml_imp = float(norm_imp[idx])
            naive_score = 0.55 * abs(corr) + 0.45 * ml_imp

            # Estimate how much the naive model *thinks* changing this feature by 15% helps
            sign = 1.0 if corr < 0 else -1.0
            perturbed = latest_row.copy()
            span = max(float(np.max(col_arr) - np.min(col_arr)), 1e-3)
            new_val = perturbed[idx] + sign * 0.25 * span
            perturbed[idx] = float(np.clip(new_val, col_arr.min(), col_arr.max()))
            alt_pred = float(np.clip(self._model.predict(perturbed.reshape(1, -1))[0], 0.0, 1.0))
            naive_delta = base_pred - alt_pred

            scored.append((col, corr, ml_imp, naive_score, naive_delta))

        # Rank controllable variables first (or all features for inspection)
        scored.sort(
            key=lambda item: (var_meta[item[0]].controllable, item[3]),
            reverse=True,
        )

        self._rankings = []
        ctrl_rank = 1
        for col, corr, ml_imp, naive_score, naive_delta in scored:
            meta = var_meta[col]
            rank = ctrl_rank if meta.controllable else len(self._feature_cols)
            if meta.controllable:
                ctrl_rank += 1
            self._rankings.append(
                CorrelationalFeatureRank(
                    variable=col,
                    label=meta.label,
                    controllable=meta.controllable,
                    pearson_corr=round(corr, 4),
                    ml_importance=round(ml_imp, 4),
                    naive_score=round(naive_score, 4),
                    naive_rank=rank,
                    naive_predicted_delta=round(naive_delta, 4),
                )
            )

        self._is_fitted = True
        return self

    def predict_failure_prob(self, values: dict[str, float]) -> float:
        """Predict failure probability directly from observational feature values."""
        if not self._is_fitted:
            raise RuntimeError("CorrelationalBaseline must be fitted before calling predict")
        row = np.array([[float(values.get(c, 0.0)) for c in self._feature_cols]], dtype=float)
        return float(np.clip(self._model.predict(row)[0], 0.0, 1.0))

    def get_controllable_rankings(self) -> list[CorrelationalFeatureRank]:
        """Return controllable variables ordered by naive correlational priority."""
        return [r for r in self._rankings if r.controllable]

    def compare_with_causal(
        self,
        causal_graph: CausalGraphResponse,
        do_effects_by_var: dict[str, float] | None = None,
    ) -> list[CorrelationComparisonItem]:
        """Produce side-by-side Correlation vs Causal comparison for controllable nodes."""
        node_map = {n.name: n for n in causal_graph.nodes}
        ctrl_ranks = self.get_controllable_rankings()

        causal_effects: dict[str, float] = {}
        for item in ctrl_ranks:
            if do_effects_by_var and item.variable in do_effects_by_var:
                causal_effects[item.variable] = float(do_effects_by_var[item.variable])
            else:
                node = node_map.get(item.variable)
                causal_effects[item.variable] = abs(node.causal_effect_on_target) if node else 0.0

        causal_order = sorted(
            ctrl_ranks,
            key=lambda r: abs(causal_effects.get(r.variable, 0.0)),
            reverse=True,
        )
        causal_rank_map = {item.variable: idx + 1 for idx, item in enumerate(causal_order)}

        comparisons: list[CorrelationComparisonItem] = []
        for item in ctrl_ranks:
            node = node_map.get(item.variable)
            effect = abs(causal_effects.get(item.variable, 0.0))
            is_proxy = (
                (node is not None and node.role == NodeRole.SPURIOUS_PROXY)
                or (abs(item.pearson_corr) >= 0.50 and effect < 0.05)
            )
            if is_proxy:
                verdict = (
                    f"Spurious proxy trap: strong correlation (r={item.pearson_corr:+.2f}) "
                    "but negligible true causal impact under do()-intervention."
                )
            elif causal_rank_map[item.variable] == 1:
                verdict = (
                    "Verified primary root cause "
                    f"(causal rank #1 vs naive rank #{item.naive_rank})."
                )
            else:
                verdict = "Secondary controllable causal lever."

            comparisons.append(
                CorrelationComparisonItem(
                    variable=item.variable,
                    label=item.label,
                    correlation_score=item.pearson_corr,
                    naive_rank=item.naive_rank,
                    estimated_do_effect=round(effect, 4),
                    causal_rank=causal_rank_map[item.variable],
                    is_spurious_proxy=is_proxy,
                    verdict=verdict,
                )
            )

        comparisons.sort(key=lambda c: c.causal_rank)
        return comparisons
