import { useEffect, useState } from "react";
import { Award, BarChart3, CheckCircle2, ShieldAlert } from "lucide-react";
import { api } from "../api/client";
import type { BenchmarkReport } from "../types/causal";

export function BenchmarkView() {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .getBenchmarkSummary()
      .then(setReport)
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Failed to load benchmark metrics")
      );
  }, []);

  if (error) {
    return (
      <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-xs text-rose-200">
        {error}
      </div>
    );
  }

  if (!report) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-8 text-center text-sm text-slate-400">
        Loading verified benchmark results...
      </div>
    );
  }

  const { summary, scenarios } = report;

  return (
    <section className="space-y-5">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Mean Causal Edge F1</span>
            <BarChart3 className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-cyan-300">
            {(summary.mean_edge_f1 * 100).toFixed(1)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Precision {(summary.mean_precision * 100).toFixed(1)}% · Recall{" "}
            {(summary.mean_recall * 100).toFixed(1)}% · Mean SHD {summary.mean_shd}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Spurious Proxy Trap Avoided</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-400">
            {(summary.proxy_trap_avoided_rate * 100).toFixed(0)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Naive ML picked spurious proxy #1 across all {scenarios.length} domains
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Mean Oracle Failure Drop</span>
            <Award className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-emerald-300">
              {summary.mean_causal_reduction_pp.toFixed(1)} pp
            </span>
            <span className="text-xs text-rose-300">
              vs {summary.mean_naive_reduction_pp.toFixed(1)} pp Naive ML
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            True failure reduction verified on ground-truth SCM oracle
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Intervention Regret</span>
            <ShieldAlert className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-emerald-300">
              {summary.mean_causal_regret.toFixed(4)}
            </span>
            <span className="text-xs text-rose-300">
              vs {summary.mean_naive_regret.toFixed(4)} Naive ML
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Excess failure risk above 15% safety threshold
          </p>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
        <h2 className="text-sm font-semibold text-white">
          Per-Domain Ground-Truth Benchmark Breakdown
        </h2>
        <p className="mt-0.5 text-xs text-slate-400">
          Reproducible results from <code className="text-cyan-300">benchmarks/run_benchmarks.py</code>
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
                <th className="py-2 pr-3">Domain Scenario</th>
                <th className="py-2 px-2 text-right">Edge F1</th>
                <th className="py-2 px-2 text-right">SHD</th>
                <th className="py-2 px-2">Naive ML #1 Pick</th>
                <th className="py-2 px-2 text-right">Naive Drop</th>
                <th className="py-2 px-2">CausalTwin #1 Action</th>
                <th className="py-2 pl-2 text-right">Causal Drop</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {scenarios.map((row) => (
                <tr key={row.dataset_id} className="hover:bg-slate-950/40">
                  <td className="py-2.5 pr-3 font-medium text-white">{row.title}</td>
                  <td className="py-2.5 px-2 text-right font-mono text-cyan-300">
                    {(row.edge_f1 * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono text-slate-300">{row.shd}</td>
                  <td className="py-2.5 px-2 font-mono text-amber-300">{row.naive_top_pick}</td>
                  <td className="py-2.5 px-2 text-right font-mono text-rose-300">
                    {row.naive_oracle_reduction_pp.toFixed(1)} pp
                  </td>
                  <td className="py-2.5 px-2 text-slate-200">{row.causal_top_action}</td>
                  <td className="py-2.5 pl-2 text-right font-mono font-semibold text-emerald-300">
                    {row.causal_oracle_reduction_pp.toFixed(1)} pp
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
