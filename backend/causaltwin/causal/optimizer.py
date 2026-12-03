"""Constrained optimization for minimum-cost failure mitigation interventions."""

from dataclasses import dataclass
from itertools import combinations

import networkx as nx

from causaltwin.causal.baseline import CorrelationalBaseline
from causaltwin.causal.explainer import build_causal_narrative, estimate_bootstrap_confidence
from causaltwin.causal.scm import StructuralCausalModel
from causaltwin.config import settings
from causaltwin.schemas.causal import (
    CausalGraphResponse,
    InterventionSpec,
    RecommendationItem,
    RecommendationResponse,
)
from causaltwin.schemas.telemetry import SystemDataset, VariableMetadata


@dataclass(frozen=True)
class InterventionCandidate:
    """Evaluated candidate intervention with predicted risk reduction and cost."""

    interventions: list[InterventionSpec]
    predicted_failure_prob: float
    failure_reduction_abs: float
    failure_reduction_rel_pct: float
    normalized_cost: float
    confidence_interval: tuple[float, float]
    causal_pathway: list[str]
    meets_threshold: bool


def _normalized_delta_cost(
    var: VariableMetadata,
    current_val: float,
    target_val: float,
    observed_span: float,
) -> float:
    span = observed_span
    if var.min_bound is not None and var.max_bound is not None:
        span = max(var.max_bound - var.min_bound, 1e-3)
    return float(var.intervention_cost * abs(target_val - current_val) / max(span, 1e-3))


def _shortest_causal_pathway(
    graph: CausalGraphResponse,
    source: str,
    target: str,
) -> list[str]:
    dag = nx.DiGraph([(e.source, e.target) for e in graph.edges])
    if dag.has_node(source) and dag.has_node(target) and nx.has_path(dag, source, target):
        return list(nx.shortest_path(dag, source=source, target=target))
    return [source]


class InterventionOptimizer:
    """Finds the smallest safe actionable interventions to prevent system failure."""

    def __init__(
        self,
        dataset: SystemDataset,
        scm: StructuralCausalModel,
        graph: CausalGraphResponse,
        target_threshold: float = settings.target_failure_threshold,
    ) -> None:
        self.dataset = dataset
        self.scm = scm
        self.graph = graph
        self.target_threshold = target_threshold
        self.var_meta = {v.name: v for v in dataset.variables}
        self.current_row = dict(dataset.rows[-1].values)
        self.spans = {
            v.name: max(
                float(scm.history_df[v.name].max() - scm.history_df[v.name].min()),
                1e-3,
            )
            for v in dataset.variables
            if v.name in scm.history_df.columns
        }

    def _clamp_to_bounds(self, var: VariableMetadata, val: float) -> float:
        low = var.min_bound if var.min_bound is not None else -float("inf")
        high = var.max_bound if var.max_bound is not None else float("inf")
        return float(min(max(val, low), high))

    def _controllable_causal_vars(self) -> list[VariableMetadata]:
        node_map = {n.name: n for n in self.graph.nodes}
        candidates = []
        for var in self.dataset.variables:
            if not var.controllable or var.name == self.dataset.target_node:
                continue
            node = node_map.get(var.name)
            if node is not None and abs(node.causal_effect_on_target) >= 0.02:
                candidates.append(var)
        return candidates

    def search_single_interventions(
        self,
        horizon_steps: int = 25,
        grid_steps: int = 16,
    ) -> list[InterventionCandidate]:
        """Sweep safe bounds per actionable causal knob to find minimum-cost mitigations."""
        candidates: list[InterventionCandidate] = []
        node_map = {n.name: n for n in self.graph.nodes}

        for var in self._controllable_causal_vars():
            current_val = float(self.current_row[var.name])
            span = self.spans.get(var.name, 1.0)
            low = var.min_bound if var.min_bound is not None else current_val - 0.5 * span
            high = var.max_bound if var.max_bound is not None else current_val + 0.5 * span

            node = node_map[var.name]
            # Move against the sign of causal effect to reduce failure risk
            move_down = node.causal_effect_on_target > 0
            end_val = low if move_down else high
            if abs(end_val - current_val) < 1e-6:
                continue

            best_threshold_cand: InterventionCandidate | None = None
            best_fallback_cand: InterventionCandidate | None = None

            for step_idx in range(1, grid_steps + 1):
                frac = step_idx / grid_steps
                cand_val = self._clamp_to_bounds(
                    var, current_val + frac * (end_val - current_val)
                )
                delta_pct = (
                    (cand_val - current_val) / abs(current_val) * 100.0
                    if abs(current_val) > 1e-8
                    else 0.0
                )
                spec = InterventionSpec(
                    variable=var.name,
                    target_value=round(cand_val, 4),
                    delta_pct=round(delta_pct, 2),
                )
                sim = self.scm.intervene([spec], horizon_steps=horizon_steps)
                cost = _normalized_delta_cost(var, current_val, cand_val, span)
                if sim.failure_reduction_abs <= 0.01:
                    continue

                cand = InterventionCandidate(
                    interventions=sim.interventions_applied,
                    predicted_failure_prob=sim.intervened_failure_prob,
                    failure_reduction_abs=sim.failure_reduction_abs,
                    failure_reduction_rel_pct=sim.failure_reduction_rel_pct,
                    normalized_cost=round(cost, 4),
                    confidence_interval=(sim.confidence_low, sim.confidence_high),
                    causal_pathway=_shortest_causal_pathway(
                        self.graph, var.name, self.dataset.target_node
                    ),
                    meets_threshold=sim.intervened_failure_prob <= self.target_threshold,
                )

                if cand.meets_threshold:
                    # First grid step moving away from current_val is the smallest safe change
                    best_threshold_cand = cand
                    break

                if (
                    best_fallback_cand is None
                    or cand.failure_reduction_abs > best_fallback_cand.failure_reduction_abs
                ):
                    best_fallback_cand = cand

            chosen = best_threshold_cand or best_fallback_cand
            if chosen is not None:
                candidates.append(chosen)

        candidates.sort(
            key=lambda c: (not c.meets_threshold, c.normalized_cost, -c.failure_reduction_abs)
        )
        return candidates

    def search_multi_interventions(
        self,
        horizon_steps: int = 25,
        fractions: tuple[float, ...] = (0.25, 0.45, 0.65),
    ) -> list[InterventionCandidate]:
        """Search sparse dual-knob interventions that jointly achieve lower total cost."""
        ctrl_vars = self._controllable_causal_vars()
        if len(ctrl_vars) < 2:
            return []

        node_map = {n.name: n for n in self.graph.nodes}
        candidates: list[InterventionCandidate] = []

        for var_a, var_b in combinations(ctrl_vars, 2):
            cur_a = float(self.current_row[var_a.name])
            cur_b = float(self.current_row[var_b.name])
            span_a = self.spans.get(var_a.name, 1.0)
            span_b = self.spans.get(var_b.name, 1.0)

            end_a = (
                (var_a.min_bound if var_a.min_bound is not None else cur_a - 0.5 * span_a)
                if node_map[var_a.name].causal_effect_on_target > 0
                else (var_a.max_bound if var_a.max_bound is not None else cur_a + 0.5 * span_a)
            )
            end_b = (
                (var_b.min_bound if var_b.min_bound is not None else cur_b - 0.5 * span_b)
                if node_map[var_b.name].causal_effect_on_target > 0
                else (var_b.max_bound if var_b.max_bound is not None else cur_b + 0.5 * span_b)
            )

            best_pair: InterventionCandidate | None = None
            for fa in fractions:
                for fb in fractions:
                    val_a = self._clamp_to_bounds(var_a, cur_a + fa * (end_a - cur_a))
                    val_b = self._clamp_to_bounds(var_b, cur_b + fb * (end_b - cur_b))
                    cost = _normalized_delta_cost(
                        var_a, cur_a, val_a, span_a
                    ) + _normalized_delta_cost(var_b, cur_b, val_b, span_b)

                    specs = [
                        InterventionSpec(variable=var_a.name, target_value=round(val_a, 4)),
                        InterventionSpec(variable=var_b.name, target_value=round(val_b, 4)),
                    ]
                    sim = self.scm.intervene(specs, horizon_steps=horizon_steps)
                    if sim.failure_reduction_abs <= 0.02:
                        continue

                    cand = InterventionCandidate(
                        interventions=sim.interventions_applied,
                        predicted_failure_prob=sim.intervened_failure_prob,
                        failure_reduction_abs=sim.failure_reduction_abs,
                        failure_reduction_rel_pct=sim.failure_reduction_rel_pct,
                        normalized_cost=round(cost, 4),
                        confidence_interval=(sim.confidence_low, sim.confidence_high),
                        causal_pathway=_shortest_causal_pathway(
                            self.graph, var_a.name, self.dataset.target_node
                        ),
                        meets_threshold=sim.intervened_failure_prob <= self.target_threshold,
                    )
                    if best_pair is None or (
                        (cand.meets_threshold and not best_pair.meets_threshold)
                        or (
                            cand.meets_threshold == best_pair.meets_threshold
                            and cand.normalized_cost < best_pair.normalized_cost
                        )
                    ):
                        best_pair = cand

            if best_pair is not None:
                candidates.append(best_pair)

        return candidates

    @staticmethod
    def pareto_rank(candidates: list[InterventionCandidate]) -> list[InterventionCandidate]:
        """Keep non-dominated Pareto-efficient candidates ordered by threshold & cost."""
        pareto: list[InterventionCandidate] = []
        for idx, cand in enumerate(candidates):
            dominated = False
            for jdx, other in enumerate(candidates):
                if idx == jdx:
                    continue
                if (
                    other.normalized_cost <= cand.normalized_cost
                    and other.failure_reduction_abs >= cand.failure_reduction_abs
                    and (
                        other.normalized_cost < cand.normalized_cost
                        or other.failure_reduction_abs > cand.failure_reduction_abs
                    )
                ):
                    dominated = True
                    break
            if not dominated:
                pareto.append(cand)

        pareto.sort(
            key=lambda c: (
                not c.meets_threshold,
                c.normalized_cost,
                -c.failure_reduction_abs,
            )
        )
        return pareto

    def recommend(self, horizon_steps: int = 25, top_k: int = 4) -> RecommendationResponse:
        """Build Pareto-ranked minimum-cost recommendations with correlation-vs-causal proof."""
        singles = self.search_single_interventions(horizon_steps=horizon_steps)
        multis = self.search_multi_interventions(horizon_steps=horizon_steps)
        combined = self.pareto_rank([*singles, *multis])
        if len(combined) < min(top_k, len(singles) + len(multis)):
            seen = {
                tuple((s.variable, s.target_value) for s in c.interventions) for c in combined
            }
            for extra in [*singles, *multis]:
                sig = tuple((s.variable, s.target_value) for s in extra.interventions)
                if sig not in seen:
                    combined.append(extra)
                    seen.add(sig)
        top_candidates = combined[:top_k]

        baseline_prob = float(self.dataset.rows[-1].failure_prob or 0.0)
        if top_candidates:
            probe = self.scm.intervene(
                top_candidates[0].interventions, horizon_steps=horizon_steps
            )
            baseline_prob = probe.baseline_failure_prob

        recommendations: list[RecommendationItem] = []
        for idx, cand in enumerate(top_candidates, start=1):
            action_parts = [
                f"{self.var_meta[s.variable].label} {s.delta_pct:+.1f}% "
                f"(to {s.target_value:.2f} {self.var_meta[s.variable].unit})".strip()
                for s in cand.interventions
            ]
            readable = " + ".join(action_parts)
            sim = self.scm.intervene(cand.interventions, horizon_steps=horizon_steps)
            unc = estimate_bootstrap_confidence(
                self.dataset,
                self.graph,
                cand.interventions,
                horizon_steps=horizon_steps,
                n_bootstrap=10,
                fitted_scm=self.scm,
            )
            explanation = build_causal_narrative(
                graph=self.graph,
                sim=sim,
                uncertainty=unc,
                pathway=cand.causal_pathway,
            )
            recommendations.append(
                RecommendationItem(
                    rank=idx,
                    interventions=cand.interventions,
                    readable_action=readable,
                    predicted_failure_prob=cand.predicted_failure_prob,
                    failure_reduction_abs=cand.failure_reduction_abs,
                    failure_reduction_rel_pct=cand.failure_reduction_rel_pct,
                    normalized_cost=cand.normalized_cost,
                    confidence_score=unc.confidence_score,
                    confidence_interval=(unc.ci_low, unc.ci_high),
                    causal_pathway=cand.causal_pathway,
                    explanation=explanation,
                )
            )

        do_effects: dict[str, float] = {}
        for var in self.dataset.variables:
            if not var.controllable or var.name == self.dataset.target_node:
                continue
            current_val = float(self.current_row[var.name])
            span = self.spans.get(var.name, 1.0)
            low = var.min_bound if var.min_bound is not None else current_val - 0.3 * span
            high = var.max_bound if var.max_bound is not None else current_val + 0.3 * span
            best_drop = 0.0
            for probe_val in (low, high):
                sim = self.scm.intervene(
                    [InterventionSpec(variable=var.name, target_value=probe_val)],
                    horizon_steps=horizon_steps,
                )
                best_drop = max(best_drop, sim.failure_reduction_abs)
            do_effects[var.name] = round(best_drop, 4)

        baseline_ml = CorrelationalBaseline().fit(self.dataset)
        comparisons = baseline_ml.compare_with_causal(self.graph, do_effects_by_var=do_effects)

        top_rec = recommendations[0].readable_action if recommendations else "No action needed"
        proxy_note = next(
            (
                f"while {c.label} (naive rank #{c.naive_rank}, r={c.correlation_score:+.2f}) "
                f"yields only {c.estimated_do_effect * 100:.1f}% improvement"
                for c in comparisons
                if c.is_spurious_proxy
            ),
            "",
        )
        headline = (
            f"Recommended smallest intervention: {top_rec}"
            + (f", {proxy_note}." if proxy_note else ".")
        )

        return RecommendationResponse(
            dataset_id=self.dataset.dataset_id,
            current_failure_prob=round(baseline_prob, 4),
            target_threshold=self.target_threshold,
            recommendations=recommendations,
            correlation_vs_causal=comparisons,
            headline_insight=headline,
        )
