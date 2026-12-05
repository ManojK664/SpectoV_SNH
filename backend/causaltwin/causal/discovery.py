"""Dynamic causal graph discovery combining lagged Granger-Ridge and CI pruning."""

from itertools import combinations

import networkx as nx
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


def _fit_ridge_rss(
    x: np.ndarray,
    y: np.ndarray,
    ridge_alpha: float = 0.2,
) -> tuple[np.ndarray, float]:
    model = Ridge(alpha=ridge_alpha, fit_intercept=False)
    model.fit(x, y)
    preds = model.predict(x)
    rss = float(np.sum((y - preds) ** 2))
    return model.coef_.astype(float), max(rss, 1e-12)


def partial_correlation_test(
    data: np.ndarray,
    i: int,
    j: int,
    cond_indices: list[int],
) -> tuple[float, float]:
    """Compute partial Pearson correlation and two-sided Fisher-z p-value."""
    n = data.shape[0]
    xi = data[:, i]
    xj = data[:, j]

    if cond_indices:
        z = data[:, cond_indices]
        z_aug = np.column_stack([np.ones(n), z])
        beta_i, *_ = np.linalg.lstsq(z_aug, xi, rcond=None)
        beta_j, *_ = np.linalg.lstsq(z_aug, xj, rcond=None)
        res_i = xi - z_aug @ beta_i
        res_j = xj - z_aug @ beta_j
    else:
        res_i = xi - float(np.mean(xi))
        res_j = xj - float(np.mean(xj))

    std_i = float(np.std(res_i))
    std_j = float(np.std(res_j))
    if std_i < 1e-10 or std_j < 1e-10:
        return 0.0, 1.0

    r = float(np.clip(np.dot(res_i, res_j) / (n * std_i * std_j), -0.9999, 0.9999))
    dof = max(n - len(cond_indices) - 3, 1)
    fisher_z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(fisher_z))))
    return r, p_value


def estimate_lagged_granger_edges(
    prep: PreparedTelemetry,
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
    min_weight: float = 0.13,
    ridge_alpha: float = 0.35,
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


def _compute_innovation_residuals(
    prep: PreparedTelemetry,
    lagged_edges: list[CausalEdge],
    max_lag: int = 2,
) -> np.ndarray:
    """Remove predictable lagged autoregressive & lagged-parent effects before CI testing."""
    cols = prep.sensor_cols
    lag_df, col_map = build_lagged_feature_matrix(prep.standardized_df, cols, max_lag=max_lag)
    residuals = np.zeros((len(lag_df), len(cols)), dtype=float)

    for idx, col in enumerate(cols):
        y = lag_df[col].to_numpy(dtype=float)
        parent_cols = [col_map[(col, lag)] for lag in range(1, max_lag + 1)]
        for edge in lagged_edges:
            if edge.target == col:
                parent_cols.append(col_map[(edge.source, edge.lag)])
        parent_cols = list(dict.fromkeys(parent_cols))
        x_lag = lag_df[parent_cols].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(x_lag, y, rcond=None)
        res = y - x_lag @ beta
        std = float(np.std(res))
        residuals[:, idx] = res / std if std > 1e-8 else res

    return residuals


def prune_and_discover_contemporaneous_edges(
    prep: PreparedTelemetry,
    lagged_edges: list[CausalEdge],
    controllable_map: dict[str, bool],
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
    min_weight: float = 0.12,
) -> tuple[list[CausalEdge], list[CausalEdge]]:
    """Run PC-style conditional independence pruning and discover contemporaneous edges."""
    cols = prep.sensor_cols
    col_to_idx = {c: i for i, c in enumerate(cols)}
    innovations = _compute_innovation_residuals(prep, lagged_edges, max_lag=max_lag)
    n_cols = len(cols)

    # Step 1: Build contemporaneous skeleton via PC-style conditional independence pruning
    adj: dict[int, set[int]] = {i: set(range(n_cols)) - {i} for i in range(n_cols)}

    for cond_size in range(0, min(4, n_cols - 1)):
        pairs = [(i, j) for i in range(n_cols) for j in range(i + 1, n_cols) if j in adj[i]]
        for i, j in pairs:
            neighbors = sorted((adj[i] | adj[j]) - {i, j})
            if len(neighbors) < cond_size:
                continue
            for cond in combinations(neighbors, cond_size):
                r, p_val = partial_correlation_test(innovations, i, j, list(cond))
                if p_val > alpha or abs(r) < min_weight:
                    adj[i].discard(j)
                    adj[j].discard(i)
                    break

    # Step 2: Orient skeleton using target sink, lagged ancestry, and causal priority
    lag_ancestors: dict[str, set[str]] = {c: set() for c in cols}
    for edge in lagged_edges:
        lag_ancestors[edge.target].add(edge.source)

    contemp_edges: list[CausalEdge] = []
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            if j not in adj[i]:
                continue
            name_i, name_j = cols[i], cols[j]
            r, p_val = partial_correlation_test(innovations, i, j, [])
            shared = sorted((adj[i] & adj[j]) - {i, j})
            if shared:
                r_dir, p_dir = partial_correlation_test(innovations, i, j, shared)
                if p_dir > alpha or abs(r_dir) < min_weight:
                    continue
                r, p_val = r_dir, p_dir

            if name_j == prep.target_node:
                src, dst = name_i, name_j
            elif name_i == prep.target_node:
                src, dst = name_j, name_i
            elif name_i in lag_ancestors[name_j] and name_j not in lag_ancestors[name_i]:
                src, dst = name_i, name_j
            elif name_j in lag_ancestors[name_i] and name_i not in lag_ancestors[name_j]:
                src, dst = name_j, name_i
            elif (
                not controllable_map.get(name_i, False)
                and controllable_map.get(name_j, False)
                and not lag_ancestors[name_i]
            ):
                src, dst = name_i, name_j
            elif (
                not controllable_map.get(name_j, False)
                and controllable_map.get(name_i, False)
                and not lag_ancestors[name_j]
            ):
                src, dst = name_j, name_i
            else:
                src_idx, dst_idx = col_to_idx[name_i], col_to_idx[name_j]
                if len(adj[src_idx]) >= len(adj[dst_idx]):
                    src, dst = name_i, name_j
                else:
                    src, dst = name_j, name_i

            src_idx = col_to_idx[src]
            dst_idx = col_to_idx[dst]
            other_nbrs = [k for k in adj[dst_idx] if k != src_idx and cols[k] != prep.target_node]
            x_reg = innovations[:, [src_idx, *other_nbrs]]
            beta, _ = _fit_ridge_rss(x_reg, innovations[:, dst_idx], ridge_alpha=0.1)
            weight = float(beta[0])

            if abs(weight) >= min_weight:
                contemp_edges.append(
                    CausalEdge(
                        source=src,
                        target=dst,
                        weight=round(weight, 4),
                        lag=0,
                        p_value=round(p_val, 6),
                        confidence=round(float(np.clip(1.0 - p_val, 0.0, 0.999)), 4),
                        edge_type="direct",
                    )
                )

    # Step 3: Prune lagged edges that vanish when conditioned on contemporaneous parents
    kept_lagged: list[CausalEdge] = []
    lag_df, col_map = build_lagged_feature_matrix(prep.standardized_df, cols, max_lag=max_lag)
    lag_arr = lag_df.to_numpy(dtype=float)
    lag_col_idx = {c: k for k, c in enumerate(lag_df.columns)}

    contemp_parents: dict[str, list[str]] = {c: [] for c in cols}
    for e in contemp_edges:
        contemp_parents[e.target].append(e.source)

    lag_parents: dict[str, list[tuple[str, int]]] = {c: [] for c in cols}
    for e in lagged_edges:
        lag_parents[e.target].append((e.source, e.lag))

    for edge in lagged_edges:
        cond_names = [col_map[(edge.target, lag)] for lag in range(1, max_lag + 1)]
        for parent in contemp_parents.get(edge.target, []):
            cond_names.append(parent)
            if edge.lag >= 1:
                cond_names.append(col_map[(parent, edge.lag)])
        for l_parent, l_lag in lag_parents.get(edge.target, []):
            if l_parent != edge.source and l_lag <= edge.lag:
                cond_names.append(col_map[(l_parent, l_lag)])
        cond_indices = [lag_col_idx[name] for name in dict.fromkeys(cond_names)]
        src_lag_idx = lag_col_idx[col_map[(edge.source, edge.lag)]]
        dst_idx = lag_col_idx[edge.target]

        r_cond, p_cond = partial_correlation_test(lag_arr, src_lag_idx, dst_idx, cond_indices)
        if p_cond <= alpha and abs(r_cond) >= min_weight:
            kept_lagged.append(edge)

    return kept_lagged, contemp_edges


def enforce_dag_acyclicity(
    edges: list[CausalEdge],
    target_node: str,
) -> list[CausalEdge]:
    """Deduplicate (source, target) pairs and greedily prune cycle-forming edges."""
    best_by_pair: dict[tuple[str, str], CausalEdge] = {}
    for edge in edges:
        if edge.source == edge.target or edge.source == target_node:
            continue
        pair = (edge.source, edge.target)
        prev = best_by_pair.get(pair)
        if prev is None:
            best_by_pair[pair] = edge
        elif edge.target == target_node and prev.lag > 0 and edge.lag == 0:
            best_by_pair[pair] = edge
        elif edge.target == target_node and prev.lag == 0 and edge.lag > 0:
            continue
        elif abs(edge.weight) > abs(prev.weight):
            best_by_pair[pair] = edge

    ranked = sorted(
        best_by_pair.values(),
        key=lambda e: (abs(e.weight) * e.confidence, e.lag == 0),
        reverse=True,
    )

    dag = nx.DiGraph()
    acyclic_edges: list[CausalEdge] = []
    for edge in ranked:
        dag.add_node(edge.source)
        dag.add_node(edge.target)
        if not nx.has_path(dag, edge.target, edge.source):
            dag.add_edge(edge.source, edge.target, weight=edge.weight, lag=edge.lag)
            acyclic_edges.append(edge)

    return acyclic_edges


def classify_node_roles_and_effects(
    edges: list[CausalEdge],
    nodes: list[CausalNode],
    target_node: str,
) -> tuple[list[CausalNode], list[CausalEdge]]:
    """Compute total causal path effects on target and classify node/edge causal roles."""
    dag = nx.DiGraph()
    for node in nodes:
        dag.add_node(node.name)
    for edge in edges:
        dag.add_edge(edge.source, edge.target, weight=edge.weight)

    node_map = {n.name: n for n in nodes}
    updated_nodes: list[CausalNode] = []

    for node in nodes:
        if node.name == target_node:
            updated_nodes.append(node.model_copy(update={"role": NodeRole.TARGET}))
            continue

        total_effect = 0.0
        if dag.has_node(node.name) and dag.has_node(target_node):
            for path in nx.all_simple_paths(dag, source=node.name, target=target_node):
                path_weight = 1.0
                for u, v in zip(path[:-1], path[1:], strict=True):
                    path_weight *= float(dag[u][v]["weight"])
                total_effect += path_weight

        out_targets = list(dag.successors(node.name))
        in_sources = list(dag.predecessors(node.name))
        drives_controllable = any(node_map[t].controllable for t in out_targets if t in node_map)
        has_ctrl_parent = any(node_map[s].controllable for s in in_sources if s in node_map)

        if not node.controllable and not has_ctrl_parent and (
            len(out_targets) >= 2 or drives_controllable
        ):
            role = NodeRole.CONFOUNDER
        elif abs(total_effect) < 0.05 and abs(node.correlation_with_target) >= 0.30:
            role = NodeRole.SPURIOUS_PROXY
        elif node.controllable and abs(total_effect) >= 0.05:
            role = NodeRole.ROOT_CAUSE
        elif not node.controllable and abs(total_effect) >= 0.05 and len(in_sources) >= 1:
            role = NodeRole.MEDIATOR
        else:
            role = NodeRole.OBSERVABLE

        updated_nodes.append(
            node.model_copy(
                update={
                    "role": role,
                    "causal_effect_on_target": round(total_effect, 4),
                }
            )
        )

    role_by_name = {n.name: n.role for n in updated_nodes}
    updated_edges: list[CausalEdge] = []
    for edge in edges:
        src_role = role_by_name.get(edge.source, NodeRole.OBSERVABLE)
        if edge.lag > 0:
            edge_type = "lagged"
        elif src_role == NodeRole.CONFOUNDER and edge.target != target_node:
            edge_type = "confounded"
        elif src_role == NodeRole.MEDIATOR and edge.target != target_node:
            edge_type = "mediated"
        else:
            edge_type = "direct"
        updated_edges.append(edge.model_copy(update={"edge_type": edge_type}))

    return updated_nodes, updated_edges


def compute_graph_drift(
    previous_graph: CausalGraphResponse,
    current_graph: CausalGraphResponse,
    drift_threshold: float = 0.22,
) -> tuple[bool, float, str]:
    """Quantify structural, edge-weight, and target-regime drift between two windows."""
    prev_weights = {(e.source, e.target): e.weight for e in previous_graph.edges}
    curr_weights = {(e.source, e.target): e.weight for e in current_graph.edges}

    all_pairs = set(prev_weights) | set(curr_weights)
    if not all_pairs:
        return False, 0.0, "No causal edges present for drift comparison."

    intersection = set(prev_weights) & set(curr_weights)
    structural_jaccard_dist = 1.0 - (len(intersection) / len(all_pairs))

    weight_diffs = [
        abs(curr_weights.get(pair, 0.0) - prev_weights.get(pair, 0.0)) for pair in all_pairs
    ]
    mean_weight_shift = float(np.mean(weight_diffs))

    prev_target = next(
        (n.baseline_mean for n in previous_graph.nodes if n.name == previous_graph.target_node),
        0.0,
    )
    curr_target = next(
        (n.baseline_mean for n in current_graph.nodes if n.name == current_graph.target_node),
        0.0,
    )
    regime_shift = abs(curr_target - prev_target)

    drift_score = float(
        np.clip(
            0.45 * structural_jaccard_dist
            + 0.35 * min(mean_weight_shift * 1.5, 1.0)
            + 0.20 * min(regime_shift * 2.0, 1.0),
            0.0,
            1.0,
        )
    )
    drift_detected = drift_score >= drift_threshold
    added = len(set(curr_weights) - set(prev_weights))
    removed = len(set(prev_weights) - set(curr_weights))
    note = (
        f"Drift score {drift_score:.2f} (+{added}/-{removed} edges, "
        f"target shift {regime_shift:+.2f})."
    )
    return drift_detected, round(drift_score, 4), note


def discover_causal_graph(
    dataset: SystemDataset,
    window_start: int | None = None,
    window_end: int | None = None,
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
    previous_graph: CausalGraphResponse | None = None,
    compare_baseline: bool = False,
) -> CausalGraphResponse:
    """Build an acyclic CausalGraphResponse with classified node roles and path effects."""
    prep = prepare_causal_inputs(dataset, window_start=window_start, window_end=window_end)
    start_idx = max(0, window_start or 0)
    end_idx = start_idx + len(prep.raw_df)

    controllable_map = {v.name: v.controllable for v in dataset.variables}
    raw_lagged = estimate_lagged_granger_edges(prep, max_lag=max_lag, alpha=alpha)
    lagged_edges, contemp_edges = prune_and_discover_contemporaneous_edges(
        prep=prep,
        lagged_edges=raw_lagged,
        controllable_map=controllable_map,
        max_lag=max_lag,
        alpha=alpha,
    )
    raw_edges = sorted([*lagged_edges, *contemp_edges], key=lambda e: abs(e.weight), reverse=True)
    edges = enforce_dag_acyclicity(raw_edges, target_node=dataset.target_node)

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

    classified_nodes, classified_edges = classify_node_roles_and_effects(
        edges=edges,
        nodes=nodes,
        target_node=dataset.target_node,
    )
    lagged_count = sum(1 for e in classified_edges if e.lag > 0)
    contemp_count = len(classified_edges) - lagged_count

    graph = CausalGraphResponse(
        dataset_id=dataset.dataset_id,
        target_node=dataset.target_node,
        window_start=start_idx,
        window_end=end_idx,
        nodes=classified_nodes,
        edges=classified_edges,
        drift_detected=False,
        drift_score=0.0,
        summary=(
            f"Discovered acyclic DAG with {len(classified_edges)} causal links "
            f"({lagged_count} lagged, {contemp_count} contemporaneous)."
        ),
    )

    ref_graph = previous_graph
    if ref_graph is None and compare_baseline and window_start is None and len(dataset.rows) >= 240:
        mid = len(dataset.rows) // 2
        ref_graph = discover_causal_graph(
            dataset=dataset,
            window_start=0,
            window_end=mid,
            max_lag=max_lag,
            alpha=alpha,
            compare_baseline=False,
        )
        recent_graph = discover_causal_graph(
            dataset=dataset,
            window_start=mid,
            window_end=len(dataset.rows),
            max_lag=max_lag,
            alpha=alpha,
            compare_baseline=False,
        )
        drift_detected, drift_score, drift_note = compute_graph_drift(ref_graph, recent_graph)
        return graph.model_copy(
            update={
                "drift_detected": drift_detected,
                "drift_score": drift_score,
                "summary": f"{graph.summary} {drift_note}",
            }
        )

    if ref_graph is not None:
        drift_detected, drift_score, drift_note = compute_graph_drift(ref_graph, graph)
        return graph.model_copy(
            update={
                "drift_detected": drift_detected,
                "drift_score": drift_score,
                "summary": f"{graph.summary} {drift_note}",
            }
        )

    return graph


def discover_dynamic_causal_timeline(
    dataset: SystemDataset,
    window_size: int = 160,
    step_size: int = 80,
    max_lag: int = 2,
    alpha: float = settings.significance_alpha,
) -> list[CausalGraphResponse]:
    """Slide across telemetry history to track evolving causal graphs and regime drift."""
    total_rows = len(dataset.rows)
    if total_rows <= window_size or window_size < 30:
        return [discover_causal_graph(dataset, max_lag=max_lag, alpha=alpha)]

    timeline: list[CausalGraphResponse] = []
    prev_graph: CausalGraphResponse | None = None

    start = 0
    while start + window_size <= total_rows:
        end = start + window_size
        current = discover_causal_graph(
            dataset=dataset,
            window_start=start,
            window_end=end,
            max_lag=max_lag,
            alpha=alpha,
            previous_graph=prev_graph,
        )
        timeline.append(current)
        prev_graph = current
        start += max(step_size, 20)

    if timeline and timeline[-1].window_end < total_rows:
        tail_start = max(0, total_rows - window_size)
        tail_graph = discover_causal_graph(
            dataset=dataset,
            window_start=tail_start,
            window_end=total_rows,
            max_lag=max_lag,
            alpha=alpha,
            previous_graph=prev_graph,
        )
        timeline.append(tail_graph)

    return timeline
