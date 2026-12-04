import { AlertTriangle, CheckCircle2, GitBranch, ShieldAlert, Sparkles } from "lucide-react";
import type {
  CausalGraphResponse,
  DatasetSummary,
  RecommendationResponse,
  SimulationResponse,
} from "../types/causal";

interface StatusOverviewBarProps {
  summary: DatasetSummary | null;
  graph: CausalGraphResponse | null;
  recommendations: RecommendationResponse | null;
  simulation: SimulationResponse | null;
}

export function StatusOverviewBar({
  summary,
  graph,
  recommendations,
  simulation,
}: StatusOverviewBarProps) {
  const baselineRisk = simulation
    ? simulation.baseline_failure_prob
    : (recommendations?.current_failure_prob ?? summary?.latest_failure_prob ?? 0);
  const activeRisk = simulation ? simulation.intervened_failure_prob : baselineRisk;
  const riskPct = (activeRisk * 100).toFixed(1);
  const isCritical = activeRisk >= 0.5;
  const isModerate = activeRisk >= 0.2 && activeRisk < 0.5;

  const primaryRoot =
    graph?.nodes
      .filter((n) => n.role === "root_cause")
      .sort((a, b) => Math.abs(b.causal_effect_on_target) - Math.abs(a.causal_effect_on_target))[0] ??
    null;

  const spuriousProxy = graph?.nodes.find((n) => n.role === "spurious_proxy") ?? null;
  const topRec = recommendations?.recommendations[0] ?? null;

  return (
    <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>{simulation ? "Simulated Failure Risk" : "Current Failure Risk"}</span>
          {isCritical ? (
            <AlertTriangle className="h-4 w-4 text-rose-400" />
          ) : (
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          )}
        </div>
        <div className="mt-2 flex items-baseline gap-2.5">
          <span
            className={`text-2xl font-bold tracking-tight ${
              isCritical ? "text-rose-400" : isModerate ? "text-amber-300" : "text-emerald-400"
            }`}
          >
            {riskPct}%
          </span>
          {simulation && (
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
              Δ {(-simulation.failure_reduction_abs * 100).toFixed(1)} pp
            </span>
          )}
        </div>
        <p className="mt-1 text-[11px] text-slate-400">
          {simulation
            ? `Baseline ${(simulation.baseline_failure_prob * 100).toFixed(1)}% · 95% CI ${(
                simulation.confidence_low * 100
              ).toFixed(1)}%–${(simulation.confidence_high * 100).toFixed(1)}%`
            : `${summary?.num_rows ?? 0} aligned steps · ${summary?.num_events ?? 0} discrete events`}
        </p>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Verified Primary Root Cause</span>
          <GitBranch className="h-4 w-4 text-cyan-400" />
        </div>
        <div className="mt-2 truncate text-lg font-semibold text-white">
          {primaryRoot ? primaryRoot.label : "Discovering..."}
        </div>
        <p className="mt-1 truncate text-[11px] text-slate-400">
          {primaryRoot
            ? `Causal path weight ${primaryRoot.causal_effect_on_target >= 0 ? "+" : ""}${primaryRoot.causal_effect_on_target.toFixed(2)}`
            : "Evaluating DAG pathways"}
          {spuriousProxy ? ` · Proxy filtered: ${spuriousProxy.label}` : ""}
        </p>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Dynamic Regime Drift</span>
          <ShieldAlert
            className={`h-4 w-4 ${graph?.drift_detected ? "text-amber-400" : "text-slate-500"}`}
          />
        </div>
        <div className="mt-2 flex items-center gap-2">
          <span
            className={`text-lg font-semibold ${
              graph?.drift_detected ? "text-amber-300" : "text-emerald-300"
            }`}
          >
            {graph?.drift_detected ? "Regime Drift Alert" : "Nominal Regime"}
          </span>
          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-mono text-slate-300">
            D={(graph?.drift_score ?? 0).toFixed(2)}
          </span>
        </div>
        <p className="mt-1 text-[11px] text-slate-400">
          Window [{graph?.window_start ?? 0}, {graph?.window_end ?? 0}) · {graph?.edges.length ?? 0} DAG edges
        </p>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Smallest Safe Intervention</span>
          <Sparkles className="h-4 w-4 text-emerald-400" />
        </div>
        <div className="mt-2 truncate text-sm font-semibold text-emerald-300">
          {topRec ? topRec.readable_action : "Computing Pareto frontier..."}
        </div>
        <p className="mt-1 text-[11px] text-slate-400">
          {topRec
            ? `Target risk ${(topRec.predicted_failure_prob * 100).toFixed(1)}% · Cost ${topRec.normalized_cost.toFixed(2)} · Conf ${(topRec.confidence_score * 100).toFixed(0)}%`
            : "Optimizing controllable parameters"}
        </p>
      </div>
    </section>
  );
}
