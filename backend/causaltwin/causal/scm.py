"""Structural Causal Model (SCM) fitting, do()-calculus surgery, and counterfactual engine."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from causaltwin.causal.discovery import discover_causal_graph
from causaltwin.data.ingestion import dataset_to_dataframe
from causaltwin.schemas.causal import (
    CausalGraphResponse,
    InterventionSpec,
    NodeDelta,
    SimulationResponse,
)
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

    def resolve_interventions(
        self,
        specs: list[InterventionSpec],
        reference_row: dict[str, float],
    ) -> tuple[dict[str, float], list[InterventionSpec]]:
        """Convert InterventionSpec entries (target_value or delta_pct) into concrete values."""
        if not self.is_fitted:
            raise RuntimeError(
                "StructuralCausalModel must be fitted before resolving interventions"
            )

        do_map: dict[str, float] = {}
        resolved_specs: list[InterventionSpec] = []

        for spec in specs:
            if spec.variable not in self.equations:
                raise KeyError(f"Variable '{spec.variable}' not found in fitted SCM")
            base_val = float(reference_row[spec.variable])
            if spec.target_value is not None:
                target_val = float(spec.target_value)
                delta_pct = (
                    ((target_val - base_val) / abs(base_val)) * 100.0
                    if abs(base_val) > 1e-8
                    else 0.0
                )
            else:
                pct = float(spec.delta_pct or 0.0)
                target_val = base_val * (1.0 + pct / 100.0)
                delta_pct = pct

            do_map[spec.variable] = target_val
            resolved_specs.append(
                InterventionSpec(
                    variable=spec.variable,
                    target_value=round(target_val, 4),
                    delta_pct=round(delta_pct, 2),
                )
            )
        return do_map, resolved_specs

    def _rollout_horizon(
        self,
        anchor_idx: int,
        horizon_steps: int,
        do_map: dict[str, float],
        noise_by_node: dict[str, float],
    ) -> list[dict[str, float]]:
        """Propagate structural equations forward over horizon_steps under graph surgery."""
        buffer: list[dict[str, float]] = [
            {col: float(self.history_df.iloc[i][col]) for col in self.topo_order}
            for i in range(max(0, anchor_idx - self.max_lag), anchor_idx + 1)
        ]

        rollout: list[dict[str, float]] = []
        for _ in range(horizon_steps):
            current: dict[str, float] = {}
            for node_name in self.topo_order:
                if node_name in do_map:
                    # Pearl do()-surgery: sever incoming parent links and clamp node value
                    current[node_name] = float(do_map[node_name])
                    continue

                eq = self.equations[node_name]
                parent_vals = [
                    current[t.variable]
                    if t.lag == 0
                    else float(buffer[-t.lag][t.variable])
                    for t in eq.parents
                ]
                current[node_name] = eq.predict_with_noise(
                    parent_vals,
                    noise_by_node.get(node_name, 0.0),
                )

            buffer.append(current)
            rollout.append(current)
        return rollout

    def intervene(
        self,
        interventions: list[InterventionSpec],
        horizon_steps: int = 30,
        reference_step: int | None = None,
    ) -> SimulationResponse:
        """Apply do(X=x) graph surgery and simulate downstream steady-state effects."""
        if not self.is_fitted:
            raise RuntimeError("StructuralCausalModel must be fitted before intervention")

        total = len(self.history_df)
        anchor_idx = (
            total - 1
            if reference_step is None
            else min(max(reference_step, self.max_lag), total - 1)
        )
        res_end = anchor_idx - self.max_lag + 1
        res_start = max(0, res_end - 8)

        # Hold regime-level exogenous noise steady across baseline vs intervened comparison
        regime_noise: dict[str, float] = {
            node_name: float(np.mean(eq.residuals[res_start:res_end]))
            if res_end > res_start
            else 0.0
            for node_name, eq in self.equations.items()
        }

        anchor_row = {col: float(self.history_df.iloc[anchor_idx][col]) for col in self.topo_order}
        do_map, resolved_specs = self.resolve_interventions(interventions, anchor_row)

        baseline_rollout = self._rollout_horizon(anchor_idx, horizon_steps, {}, regime_noise)
        do_rollout = self._rollout_horizon(anchor_idx, horizon_steps, do_map, regime_noise)

        return self._build_simulation_response(
            resolved_specs=resolved_specs,
            baseline_rollout=baseline_rollout,
            alt_rollout=do_rollout,
            explanation_prefix="Applying",
        )

    def _build_simulation_response(
        self,
        resolved_specs: list[InterventionSpec],
        baseline_rollout: list[dict[str, float]],
        alt_rollout: list[dict[str, float]],
        explanation_prefix: str,
        step_note: str = "",
    ) -> SimulationResponse:
        """Assemble confidence intervals, NodeDeltas, and trajectory comparison."""
        base_final = baseline_rollout[-1]
        alt_final = alt_rollout[-1]

        base_prob = float(np.clip(base_final[self.target_node], 0.0, 1.0))
        alt_prob = float(np.clip(alt_final[self.target_node], 0.0, 1.0))
        reduction_abs = base_prob - alt_prob
        reduction_rel = (reduction_abs / base_prob * 100.0) if base_prob > 1e-6 else 0.0

        target_eq = self.equations[self.target_node]
        clamped_p = float(np.clip(alt_prob, 1e-4, 1.0 - 1e-4))
        center_logit = float(np.log(clamped_p / (1.0 - clamped_p)))
        margin = 1.96 * max(target_eq.noise_std, 0.12)
        conf_low = float(np.clip(_sigmoid(center_logit - margin), 0.0, 1.0))
        conf_high = float(np.clip(_sigmoid(center_logit + margin), 0.0, 1.0))

        node_deltas: list[NodeDelta] = []
        for col in self.topo_order:
            if col == self.target_node:
                continue
            before = float(base_final[col])
            after = float(alt_final[col])
            delta = after - before
            delta_pct = (delta / abs(before) * 100.0) if abs(before) > 1e-8 else 0.0
            node_deltas.append(
                NodeDelta(
                    variable=col,
                    label=self.variable_labels.get(col, col),
                    before=round(before, 4),
                    after=round(after, 4),
                    delta=round(delta, 4),
                    delta_pct=round(delta_pct, 2),
                )
            )

        action_desc = ", ".join(
            f"{spec.variable} ({spec.delta_pct:+.1f}%)" for spec in resolved_specs
        )
        explanation = (
            f"{explanation_prefix} do({action_desc}){step_note} is predicted to shift "
            f"{self.target_node} from {base_prob * 100:.1f}% to {alt_prob * 100:.1f}% "
            f"(Δ {reduction_abs * 100:+.1f} pp, {reduction_rel:+.1f}% relative)."
        )

        return SimulationResponse(
            dataset_id=self.dataset_id,
            interventions_applied=resolved_specs,
            baseline_failure_prob=round(base_prob, 4),
            intervened_failure_prob=round(alt_prob, 4),
            failure_reduction_abs=round(reduction_abs, 4),
            failure_reduction_rel_pct=round(reduction_rel, 2),
            confidence_low=round(conf_low, 4),
            confidence_high=round(conf_high, 4),
            identifiable=True,
            node_deltas=node_deltas,
            observed_trajectory=[
                round(float(np.clip(step[self.target_node], 0.0, 1.0)), 4)
                for step in baseline_rollout
            ],
            counterfactual_trajectory=[
                round(float(np.clip(step[self.target_node], 0.0, 1.0)), 4)
                for step in alt_rollout
            ],
            explanation=explanation,
        )

    def abduct_exogenous_noise(self, start_step: int, end_step: int) -> list[dict[str, float]]:
        """Step 1 (Abduction): extract observed noise U_i(t) for [start_step, end_step)."""
        if not self.is_fitted:
            raise RuntimeError("StructuralCausalModel must be fitted before abduction")

        safe_start = max(self.max_lag, start_step)
        safe_end = min(len(self.history_df), end_step)
        abduced: list[dict[str, float]] = []
        for idx in range(safe_start, safe_end):
            res_idx = idx - self.max_lag
            abduced.append(
                {
                    node_name: float(eq.residuals[res_idx])
                    for node_name, eq in self.equations.items()
                }
            )
        return abduced

    def counterfactual(
        self,
        interventions: list[InterventionSpec],
        horizon_steps: int = 30,
        reference_step: int | None = None,
    ) -> SimulationResponse:
        """Pearl 3-step Counterfactual (Abduction -> Action -> Prediction) on observed history."""
        if not self.is_fitted:
            raise RuntimeError("StructuralCausalModel must be fitted before counterfactual query")

        total = len(self.history_df)
        end_idx = (
            total - 1
            if reference_step is None
            else min(max(reference_step, self.max_lag), total - 1)
        )
        start_idx = max(self.max_lag, end_idx - horizon_steps + 1)

        anchor_row = {col: float(self.history_df.iloc[end_idx][col]) for col in self.topo_order}
        do_map, resolved_specs = self.resolve_interventions(interventions, anchor_row)

        # Step 1: Abduct historical exogenous noises U_i(t) across [start_idx, end_idx]
        abduced_noises = self.abduct_exogenous_noise(start_idx, end_idx + 1)

        # Build historical lag buffer just prior to start_idx
        buffer: list[dict[str, float]] = [
            {col: float(self.history_df.iloc[i][col]) for col in self.topo_order}
            for i in range(max(0, start_idx - self.max_lag), start_idx)
        ]

        observed_rollout: list[dict[str, float]] = []
        cf_rollout: list[dict[str, float]] = []

        # Steps 2 & 3: Action (do_map surgery) + Prediction under abducted noise U_i(t)
        for offset, step_idx in enumerate(range(start_idx, end_idx + 1)):
            obs_row = {col: float(self.history_df.iloc[step_idx][col]) for col in self.topo_order}
            observed_rollout.append(obs_row)

            step_noise = abduced_noises[offset]
            cf_state: dict[str, float] = {}
            for node_name in self.topo_order:
                if node_name in do_map:
                    cf_state[node_name] = float(do_map[node_name])
                    continue

                eq = self.equations[node_name]
                parent_vals = [
                    cf_state[t.variable]
                    if t.lag == 0
                    else float(buffer[-t.lag][t.variable])
                    for t in eq.parents
                ]
                cf_state[node_name] = eq.predict_with_noise(
                    parent_vals,
                    step_noise.get(node_name, 0.0),
                )

            buffer.append(cf_state)
            cf_rollout.append(cf_state)

        return self._build_simulation_response(
            resolved_specs=resolved_specs,
            baseline_rollout=observed_rollout,
            alt_rollout=cf_rollout,
            explanation_prefix="Counterfactual replay with",
            step_note=f" from step {start_idx} to {end_idx}",
        )
