import { AlertOctagon, CheckCircle2, Scale } from "lucide-react";
import type { RecommendationResponse } from "../types/causal";

interface CorrelationVsCausalCardProps {
  recommendations: RecommendationResponse | null;
}

export function CorrelationVsCausalCard({ recommendations }: CorrelationVsCausalCardProps) {
  if (!recommendations) return null;

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-3">
      <div className="flex items-start justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <Scale className="h-4 w-4 text-amber-400" />
          <div>
            <h2 className="text-sm font-semibold text-white">
              Correlation vs. Causation Proof
            </h2>
            <p className="text-[11px] text-slate-400">
              Conventional ML ranks confounded proxies #1 — CausalTwin isolates true do() impact
            </p>
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-3 py-2.5 text-xs text-cyan-100">
        {recommendations.headline_insight}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
              <th className="py-2 pr-2">Controllable Knob</th>
              <th className="py-2 px-2 text-center">Naive ML Rank</th>
              <th className="py-2 px-2 text-center">Causal Rank</th>
              <th className="py-2 px-2 text-right">Obs. Corr (r)</th>
              <th className="py-2 px-2 text-right">Max do() Drop</th>
              <th className="py-2 pl-2">Verdict</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {recommendations.correlation_vs_causal.map((row) => (
              <tr key={row.variable} className="hover:bg-slate-950/40">
                <td className="py-2.5 pr-2 font-medium text-slate-100">{row.label}</td>
                <td className="py-2.5 px-2 text-center font-mono">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[11px] ${
                      row.is_spurious_proxy
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    #{row.naive_rank}
                  </span>
                </td>
                <td className="py-2.5 px-2 text-center font-mono">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[11px] ${
                      row.causal_rank === 1
                        ? "bg-emerald-500/20 text-emerald-300 font-bold"
                        : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    #{row.causal_rank}
                  </span>
                </td>
                <td className="py-2.5 px-2 text-right font-mono text-slate-300">
                  {row.correlation_score >= 0 ? "+" : ""}
                  {row.correlation_score.toFixed(2)}
                </td>
                <td className="py-2.5 px-2 text-right font-mono">
                  <span
                    className={
                      row.is_spurious_proxy ? "text-rose-300" : "text-emerald-300 font-semibold"
                    }
                  >
                    {(row.estimated_do_effect * 100).toFixed(1)} pp
                  </span>
                </td>
                <td className="py-2.5 pl-2">
                  <span
                    className={`inline-flex items-center gap-1 text-[11px] ${
                      row.is_spurious_proxy ? "text-amber-300" : "text-emerald-300"
                    }`}
                  >
                    {row.is_spurious_proxy ? (
                      <AlertOctagon className="h-3.5 w-3.5 shrink-0" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span>{row.is_spurious_proxy ? "Spurious Proxy Trap" : "Verified Causal Lever"}</span>
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
