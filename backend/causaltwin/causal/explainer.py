"""Bootstrap uncertainty quantification, identifiability checks, and explanations."""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from causaltwin.causal.scm import StructuralCausalModel, _logit
from causaltwin.config import settings
from causaltwin.schemas.causal import (
    CausalGraphResponse,
    InterventionSpec,
    SimulationResponse,
)
from causaltwin.schemas.telemetry import SystemDataset


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Pearl backdoor criterion assessment for a treatment -> target query."""

    treatment: str
    target: str
    identifiable: bool
    adjustment_set: list[str]
    backdoor_paths: list[list[str]]
    rationale: str


@dataclass(frozen=True)
class BootstrapUncertainty:
    """Bootstrap-derived uncertainty bounds on interventional failure probability."""

    mean_intervened_prob: float
    ci_low: float
    ci_high: float
    mean_reduction_abs: float
    reduction_ci_low: float
    reduction_ci_high: float
    confidence_score: float
    n_bootstrap: int


@dataclass(frozen=True)
class _NodeBootstrapSolver:
    """Precomputed closed-form Ridge projection for fast bootstrap refitting."""

    node: str
    parents: list[tuple[str, int]]
    x_orig: np.ndarray
    x_mean: np.ndarray
    proj_matrix: np.ndarray
    y_orig_space: np.ndarray
    base_y_hat: np.ndarray
    residuals: np.ndarray
    is_probability_target: bool


def _build_bootstrap_solvers(base_scm: StructuralCausalModel) -> list[_NodeBootstrapSolver]:
    """Precompute Ridge linear solvers once before running bootstrap iterations."""
    df = base_scm.history_df
    start_row = base_scm.max_lag
    solvers: list[_NodeBootstrapSolver] = []

    for node_name in base_scm.topo_order:
        eq = base_scm.equations[node_name]
        y_orig = df[node_name].to_numpy(dtype=float)[start_row:]
        y_orig_space = _logit(y_orig) if eq.is_probability_target else y_orig
        parent_refs = [(t.variable, t.lag) for t in eq.parents]

        if not parent_refs:
            base_hat = np.full(len(y_orig_space), eq.intercept, dtype=float)
            solvers.append(
                _NodeBootstrapSolver(
                    node=node_name,
                    parents=[],
                    x_orig=np.empty((len(y_orig_space), 0), dtype=float),
                    x_mean=np.empty(0, dtype=float),
                    proj_matrix=np.empty((0, len(y_orig_space)), dtype=float),
                    y_orig_space=y_orig_space,
                    base_y_hat=base_hat,
                    residuals=eq.residuals,
                    is_probability_target=eq.is_probability_target,
                )
            )
            continue

        x_orig = np.column_stack(
            [
                df[var].to_numpy(dtype=float)[start_row - lag : len(df) - lag]
                for var, lag in parent_refs
            ]
        )
        x_mean = np.mean(x_orig, axis=0)
        col_stds = np.std(x_orig, axis=0)
        safe_stds = np.where(col_stds > 1e-8, col_stds, 1.0)
        x_scaled = (x_orig - x_mean) / safe_stds
        n_feat = x_scaled.shape[1]
        gram = x_scaled.T @ x_scaled + base_scm.ridge_alpha * np.eye(n_feat)
        proj_scaled = np.linalg.solve(gram, x_scaled.T)
        proj_raw = proj_scaled / safe_stds[:, None]
        base_hat = eq.intercept + x_orig @ np.asarray(eq.weights, dtype=float)

        solvers.append(
            _NodeBootstrapSolver(
                node=node_name,
                parents=parent_refs,
                x_orig=x_orig,
                x_mean=x_mean,
                proj_matrix=proj_raw,
                y_orig_space=y_orig_space,
                base_y_hat=base_hat,
                residuals=eq.residuals,
                is_probability_target=eq.is_probability_target,
            )
        )
    return solvers


def _fast_residual_bootstrap_scm(
    base_scm: StructuralCausalModel,
    solvers: list[_NodeBootstrapSolver],
    rng: np.random.Generator,
) -> StructuralCausalModel:
    """Refit SCM structural equations via vectorized precomputed Ridge solvers."""
    boot_scm = StructuralCausalModel(ridge_alpha=base_scm.ridge_alpha)
    boot_scm.graph = base_scm.graph
    boot_scm.topo_order = base_scm.topo_order
    boot_scm.max_lag = base_scm.max_lag
    boot_scm.dataset_id = base_scm.dataset_id
    boot_scm.target_node = base_scm.target_node
    boot_scm.variable_labels = base_scm.variable_labels
    boot_scm.history_df = base_scm.history_df
    boot_scm.equations = {}

    for solver in solvers:
        base_eq = base_scm.equations[solver.node]
        n_res = len(solver.residuals)
        if n_res == 0:
            boot_scm.equations[solver.node] = base_eq
            continue

        sampled_u = rng.choice(solver.residuals, size=n_res, replace=True)
        y_star_space = solver.base_y_hat + sampled_u
        if solver.is_probability_target:
            y_star_space = np.clip(y_star_space, -9.2, 9.2)

        y_mean = float(np.mean(y_star_space))
        if not solver.parents:
            residuals = solver.y_orig_space - y_mean
            boot_scm.equations[solver.node] = type(base_eq)(
                node=solver.node,
                parents=[],
                intercept=y_mean,
                weights=[],
                is_probability_target=solver.is_probability_target,
                noise_std=float(np.std(residuals)),
                r2_score=base_eq.r2_score,
                residuals=residuals,
            )
            continue

        weights_arr = solver.proj_matrix @ (y_star_space - y_mean)
        intercept = float(y_mean - np.dot(solver.x_mean, weights_arr))
        residuals = solver.y_orig_space - (intercept + solver.x_orig @ weights_arr)

        boot_scm.equations[solver.node] = type(base_eq)(
            node=solver.node,
            parents=base_eq.parents,
            intercept=intercept,
            weights=weights_arr.astype(float).tolist(),
            is_probability_target=solver.is_probability_target,
            noise_std=float(np.std(residuals)),
            r2_score=base_eq.r2_score,
            residuals=residuals,
        )

    boot_scm.is_fitted = True
    return boot_scm


def estimate_bootstrap_confidence(
    dataset: SystemDataset,
    graph: CausalGraphResponse,
    interventions: list[InterventionSpec],
    horizon_steps: int = 25,
    n_bootstrap: int = settings.bootstrap_samples,
    seed: int = settings.default_seed,
    fitted_scm: StructuralCausalModel | None = None,
) -> BootstrapUncertainty:
    """Quantify 95% confidence bounds via vectorized residual bootstrap over the SCM."""
    rng = np.random.default_rng(seed)
    base_scm = fitted_scm or StructuralCausalModel().fit(dataset, graph=graph)
    point_sim = base_scm.intervene(interventions, horizon_steps=horizon_steps)
    solvers = _build_bootstrap_solvers(base_scm)

    intervened_probs: list[float] = []
    reductions: list[float] = []

    for _ in range(max(n_bootstrap, 8)):
        boot_scm = _fast_residual_bootstrap_scm(base_scm, solvers=solvers, rng=rng)
        sim = boot_scm.intervene(interventions, horizon_steps=horizon_steps)
        intervened_probs.append(sim.intervened_failure_prob)
        reductions.append(sim.failure_reduction_abs)

    prob_arr = np.asarray(intervened_probs, dtype=float)
    red_arr = np.asarray(reductions, dtype=float)

    ci_low = float(min(np.percentile(prob_arr, 2.5), point_sim.intervened_failure_prob))
    ci_high = float(max(np.percentile(prob_arr, 97.5), point_sim.intervened_failure_prob))
    red_low = float(min(np.percentile(red_arr, 2.5), point_sim.failure_reduction_abs))
    red_high = float(max(np.percentile(red_arr, 97.5), point_sim.failure_reduction_abs))

    ci_width = max(ci_high - ci_low, 0.0)
    mean_abs_red = abs(float(np.mean(red_arr)))
    stability = 1.0 - min(ci_width / max(mean_abs_red + 0.15, 0.15), 1.0)
    conf_score = float(np.clip(0.55 + 0.44 * stability, 0.50, 0.99))

    return BootstrapUncertainty(
        mean_intervened_prob=round(float(np.mean(prob_arr)), 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        mean_reduction_abs=round(float(np.mean(red_arr)), 4),
        reduction_ci_low=round(red_low, 4),
        reduction_ci_high=round(red_high, 4),
        confidence_score=round(conf_score, 4),
        n_bootstrap=len(intervened_probs),
    )


def check_backdoor_identifiability(
    graph: CausalGraphResponse,
    treatment: str,
    target: str | None = None,
) -> IdentifiabilityReport:
    """Verify Pearl's Backdoor Criterion for P(target | do(treatment))."""
    dst = target or graph.target_node
    dag = nx.DiGraph()
    for node in graph.nodes:
        dag.add_node(node.name)
    for edge in graph.edges:
        dag.add_edge(edge.source, edge.target)

    if not dag.has_node(treatment) or not dag.has_node(dst):
        return IdentifiabilityReport(
            treatment=treatment,
            target=dst,
            identifiable=False,
            adjustment_set=[],
            backdoor_paths=[],
            rationale=f"Node '{treatment}' or '{dst}' missing from causal graph.",
        )

    descendants = nx.descendants(dag, treatment) | {treatment}
    parents = sorted(dag.predecessors(treatment))
    # Any backdoor path begins with an incoming edge parent -> treatment and reaches dst
    # without traversing descendants of treatment.
    undirected = dag.to_undirected()
    backdoor_paths: list[list[str]] = []
    for parent in parents:
        for path in nx.all_simple_paths(undirected, source=parent, target=dst, cutoff=6):
            if treatment in path or any(node in descendants for node in path):
                continue
            backdoor_paths.append([treatment, *path])

    observed_names = {n.name for n in graph.nodes}
    adjustment_set = [p for p in parents if p in observed_names and p not in descendants]
    identifiable = all(
        any(adj_node in path[1:] for adj_node in adjustment_set) for path in backdoor_paths
    )

    if not backdoor_paths:
        rationale = (
            f"No unblocked backdoor paths from {treatment} to {dst}; "
            "effect is directly identifiable."
        )
    elif identifiable:
        adj_str = ", ".join(adjustment_set)
        rationale = (
            f"Backdoor criterion satisfied: controlling for [{adj_str}] blocks "
            f"{len(backdoor_paths)} confounding path(s)."
        )
    else:
        rationale = (
            f"Potential unblocked backdoor path(s) remain between {treatment} and {dst}."
        )

    return IdentifiabilityReport(
        treatment=treatment,
        target=dst,
        identifiable=identifiable,
        adjustment_set=adjustment_set,
        backdoor_paths=backdoor_paths,
        rationale=rationale,
    )


def build_causal_narrative(
    graph: CausalGraphResponse,
    sim: SimulationResponse,
    uncertainty: BootstrapUncertainty | None = None,
    pathway: list[str] | None = None,
) -> str:
    """Generate a judge-ready causal narrative explaining why an intervention works."""
    label_map = {n.name: n.label for n in graph.nodes}
    actions = [
        f"{label_map.get(s.variable, s.variable)} ({s.delta_pct:+.1f}%)"
        for s in sim.interventions_applied
    ]
    action_text = " + ".join(actions)

    path_nodes = pathway or []
    if not path_nodes and sim.interventions_applied:
        dag = nx.DiGraph([(e.source, e.target) for e in graph.edges])
        primary = sim.interventions_applied[0].variable
        if dag.has_node(primary) and dag.has_node(graph.target_node) and nx.has_path(
            dag, primary, graph.target_node
        ):
            path_nodes = list(nx.shortest_path(dag, source=primary, target=graph.target_node))

    if len(path_nodes) >= 2:
        chain = " -> ".join(label_map.get(n, n) for n in path_nodes)
        path_clause = f" via [{chain}]"
    else:
        path_clause = " (no active causal path to failure target)"

    ci_low = uncertainty.ci_low if uncertainty else sim.confidence_low
    ci_high = uncertainty.ci_high if uncertainty else sim.confidence_high
    conf_note = (
        f", Confidence: {uncertainty.confidence_score:.2f}"
        if uncertainty is not None
        else ""
    )

    ident_note = ""
    if sim.interventions_applied:
        report = check_backdoor_identifiability(graph, sim.interventions_applied[0].variable)
        if report.adjustment_set:
            adj_labels = [label_map.get(a, a) for a in report.adjustment_set]
            ident_note = f" Backdoor confounding controlled via [{', '.join(adj_labels)}]."

    target_label = label_map.get(graph.target_node, graph.target_node)
    return (
        f"Adjusting {action_text}{path_clause} shifts {target_label} "
        f"from {sim.baseline_failure_prob * 100:.1f}% to {sim.intervened_failure_prob * 100:.1f}% "
        f"(95% CI: {ci_low * 100:.1f}%-{ci_high * 100:.1f}%{conf_note}).{ident_note}"
    )
