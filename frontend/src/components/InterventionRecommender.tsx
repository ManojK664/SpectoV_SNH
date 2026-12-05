import { ArrowRight, Sparkles, Zap } from "lucide-react";
import type { InterventionSpec, RecommendationResponse } from "../types/causal";

interface InterventionRecommenderProps {
  recommendations: RecommendationResponse | null;
  onApply: (interventions: InterventionSpec[]) => void;
}

export function InterventionRecommender({
  recommendations,
  onApply,
}: InterventionRecommenderProps) {
  if (!recommendations) return null;

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-3">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-emerald-400" />
          <div>
            <h2 className="text-sm font-semibold text-white">
              Minimum-Cost Intervention Recommendations
            </h2>
            <p className="text-[11px] text-slate-400">
              Pareto-optimal actionable changes driving failure risk below{" "}
              {(recommendations.target_threshold * 100).toFixed(0)}%
            </p>
          </div>
        </div>
      </div>

      <div className="space-y-2.5">
        {recommendations.recommendations.map((item) => {
          const [ciLow, ciHigh] = item.confidence_interval;
          const leftPct = Math.max(0, Math.min(100, ciLow * 100));
          const widthPct = Math.max(3, Math.min(100 - leftPct, (ciHigh - ciLow) * 100));
          const pointPct = Math.max(0, Math.min(100, item.predicted_failure_prob * 100));

          return (
            <div
              key={item.rank}
              className={`rounded-xl border p-3 transition ${
                item.rank === 1
                  ? "border-emerald-500/40 bg-emerald-500/5"
                  : "border-slate-800 bg-slate-950/60"
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-md px-1.5 py-0.5 text-[10px] font-bold ${
                        item.rank === 1
                          ? "bg-emerald-500 text-slate-950"
                          : "bg-slate-800 text-slate-300"
                      }`}
                    >
                      #{item.rank}
                    </span>
                    <span className="text-xs font-semibold text-white">{item.readable_action}</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1 text-[10px] text-slate-400">
                    {item.causal_pathway.map((node, idx) => (
                      <span key={`${node}-${idx}`} className="inline-flex items-center gap-1">
                        {idx > 0 && <ArrowRight className="h-2.5 w-2.5 text-slate-600" />}
                        <span className="font-mono text-cyan-300/90">{node}</span>
                      </span>
                    ))}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => onApply(item.interventions)}
                  className="inline-flex items-center gap-1 rounded-lg bg-cyan-500/15 px-2.5 py-1.5 text-[11px] font-semibold text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500 hover:text-slate-950 transition"
                >
                  <Zap className="h-3 w-3" />
                  Apply in Simulator
                </button>
              </div>

              <div className="mt-2.5 grid grid-cols-3 gap-2 text-[11px]">
                <div>
                  <span className="text-slate-400">Predicted Risk:</span>{" "}
                  <span className="font-mono font-semibold text-emerald-300">
                    {(item.predicted_failure_prob * 100).toFixed(1)}%
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Cost Index:</span>{" "}
                  <span className="font-mono text-slate-200">
                    {item.normalized_cost.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Confidence:</span>{" "}
                  <span className="font-mono text-cyan-300">
                    {(item.confidence_score * 100).toFixed(0)}%
                  </span>
                </div>
              </div>

              <div className="mt-2">
                <div className="flex justify-between text-[9px] font-mono text-slate-500 mb-1">
                  <span>0% risk</span>
                  <span>
                    95% Bootstrap CI: {(ciLow * 100).toFixed(1)}% – {(ciHigh * 100).toFixed(1)}%
                  </span>
                  <span>100%</span>
                </div>
                <div className="relative h-2 w-full rounded-full bg-slate-800">
                  <div
                    className="absolute top-0 h-2 rounded-full bg-emerald-500/40 border border-emerald-400/60"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                  <div
                    className="absolute -top-0.5 h-3 w-1 rounded-full bg-white"
                    style={{ left: `${pointPct}%` }}
                  />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
