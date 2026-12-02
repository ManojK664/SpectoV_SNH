"""Structural Causal Model (SCM) fitting, do()-calculus surgery, and counterfactual engine."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from causaltwin.causal.discovery import discover_causal_graph
from causaltwin.data.ingestion import dataset_to_dataframe
from causaltwin.schemas.causal import CausalGraphResponse
from causaltwin.schemas.telemetry import SystemDataset


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


@dataclass(frozen=True)
class ParentTerm:
    """Single causal parent reference with discovered time lag."""

    variable: str
    lag: int


@dataclass(frozen=True)
class StructuralEquation:
    """Fitted structural mechanism X_i = f_i(PA_i) + U_i."""

    node: str
    parents: list[ParentTerm]
    intercept: float
    weights: list[float]
    is_probability_target: bool
    noise_std: float
    r2_score: float
    residuals: np.ndarray

    def predict_deterministic(self, parent_values: list[float]) -> float:
        """Evaluate f_i(PA_i) without adding exogenous noise U_i."""
        linear = self.intercept + sum(
            w * val for w, val in zip(self.weights, parent_values, strict=True)
        )
        if self.is_probability_target:
            return float(np.clip(_sigmoid(linear), 0.0, 1.0))
        return float(linear)

    def predict_with_noise(self, parent_values: list[float], noise: float) -> float:
        """Evaluate f_i(PA_i, U_i) applying exogenous noise in structural space."""
        linear = (
            self.intercept
            + sum(w * val for w, val in zip(self.weights, parent_values, strict=True))
            + noise
        )
        if self.is_probability_target:
            return float(np.clip(_sigmoid(linear), 0.0, 1.0))
        return float(linear)


class StructuralCausalModel:
    """Fitted Structural Causal Model over a discovered acyclic causal DAG."""

    def __init__(self, ridge_alpha: float = 0.5) -> None:
        self.ridge_alpha = ridge_alpha
        self.graph: CausalGraphResponse | None = None
        self.topo_order: list[str] = []
        self.equations: dict[str, StructuralEquation] = {}
        self.history_df: pd.DataFrame = pd.DataFrame()
        self.max_lag: int = 0
        self.dataset_id: str = ""
        self.target_node: str = ""
        self.variable_labels: dict[str, str] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        dataset: SystemDataset,
        graph: CausalGraphResponse | None = None,
    ) -> "StructuralCausalModel":
        """Fit structural equations in topological order along the discovered DAG."""
        resolved_graph = graph or discover_causal_graph(dataset)
        df = dataset_to_dataframe(dataset, include_event_flags=False)

        dag = nx.DiGraph()
        for node in resolved_graph.nodes:
            dag.add_node(node.name)
        for edge in resolved_graph.edges:
            dag.add_edge(edge.source, edge.target)

        if not nx.is_directed_acyclic_graph(dag):
            raise ValueError("Causal graph passed to StructuralCausalModel must be acyclic")

        topo_order = list(nx.topological_sort(dag))
        max_lag = max((e.lag for e in resolved_graph.edges), default=0)
        start_row = max(max_lag, 0)

        parents_by_node: dict[str, list[ParentTerm]] = {name: [] for name in topo_order}
        for edge in resolved_graph.edges:
            parents_by_node[edge.target].append(ParentTerm(variable=edge.source, lag=edge.lag))

        equations: dict[str, StructuralEquation] = {}
        n_fit = len(df) - start_row

        for node_name in topo_order:
            is_target = node_name == dataset.target_node
            y_raw = df[node_name].to_numpy(dtype=float)[start_row:]
            y_space = _logit(y_raw) if is_target else y_raw
            parent_terms = parents_by_node[node_name]

            if not parent_terms:
                mean_val = float(np.mean(y_space))
                residuals = y_space - mean_val
                equations[node_name] = StructuralEquation(
                    node=node_name,
                    parents=[],
                    intercept=mean_val,
                    weights=[],
                    is_probability_target=is_target,
                    noise_std=float(np.std(residuals)),
                    r2_score=1.0 if float(np.var(y_space)) < 1e-10 else 0.0,
                    residuals=residuals,
                )
                continue

            x_cols: list[np.ndarray] = []
            for term in parent_terms:
                end_idx = len(df) - term.lag
                begin_idx = start_row - term.lag
                x_cols.append(df[term.variable].to_numpy(dtype=float)[begin_idx:end_idx])

            x_mat = np.column_stack(x_cols)
            col_stds = np.std(x_mat, axis=0)
            safe_stds = np.where(col_stds > 1e-8, col_stds, 1.0)
            x_scaled = x_mat / safe_stds

            reg = Ridge(alpha=self.ridge_alpha, fit_intercept=True)
            reg.fit(x_scaled, y_space)
            raw_weights = (reg.coef_ / safe_stds).astype(float).tolist()
            intercept = float(reg.intercept_)

            y_hat = intercept + x_mat @ np.asarray(raw_weights, dtype=float)
            residuals = y_space - y_hat
            ss_res = float(np.sum(residuals**2))
            ss_tot = float(np.sum((y_space - np.mean(y_space)) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-10 else 1.0

            equations[node_name] = StructuralEquation(
                node=node_name,
                parents=parent_terms,
                intercept=intercept,
                weights=raw_weights,
                is_probability_target=is_target,
                noise_std=float(np.std(residuals)),
                r2_score=round(float(np.clip(r2, 0.0, 1.0)), 4),
                residuals=residuals,
            )

        self.graph = resolved_graph
        self.topo_order = topo_order
        self.equations = equations
        self.history_df = df.reset_index(drop=True)
        self.max_lag = max_lag
        self.dataset_id = dataset.dataset_id
        self.target_node = dataset.target_node
        self.variable_labels = {v.name: v.label for v in dataset.variables}
        self.is_fitted = n_fit > 0
        return self

    def reconstruct_step(self, step_index: int = -1) -> dict[str, float]:
        """Reconstruct observed node values at a given step using inferred U_i residuals."""
        if not self.is_fitted:
            raise RuntimeError("StructuralCausalModel must be fitted before reconstruction")

        total = len(self.history_df)
        idx = total + step_index if step_index < 0 else step_index
        if idx < self.max_lag or idx >= total:
            raise IndexError(
                f"step_index {idx} must be within [{self.max_lag}, {total - 1}]"
            )

        res_idx = idx - self.max_lag
        reconstructed: dict[str, float] = {}
        for node_name in self.topo_order:
            eq = self.equations[node_name]
            parent_vals = [
                reconstructed[t.variable]
                if t.lag == 0
                else float(self.history_df.iloc[idx - t.lag][t.variable])
                for t in eq.parents
            ]
            noise = float(eq.residuals[res_idx])
            reconstructed[node_name] = round(eq.predict_with_noise(parent_vals, noise), 4)
        return reconstructed
