import { GitCommitHorizontal } from "lucide-react";
import type { SimulationResponse } from "../types/causal";

interface DownstreamCascadeTableProps {
  simulation: SimulationResponse | null;
}

export function DownstreamCascadeTable({ simulation }: DownstreamCascadeTableProps) {
  if (!simulation || simulation.node_deltas.length === 0) return null;

  const sorted = [...simulation.node_deltas].sort(
    (a, b) => Math.abs(b.delta_pct) - Math.abs(a.delta_pct)
  );

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2">
      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-300">
        <span className="inline-flex items-center gap-1.5">
          <GitCommitHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          Downstream Cascade Propagation
        </span>
        <span className="font-mono text-slate-400">Before → After</span>
      </div>

      <div className="space-y-1.5">
        {sorted.map((item) => {
          const moved = Math.abs(item.delta_pct) >= 0.2;
          const barWidth = Math.min(100, Math.abs(item.delta_pct) * 2.5);
          return (
            <div
              key={item.variable}
              className="rounded-lg border border-slate-800/80 bg-slate-900/60 px-2.5 py-1.5 text-[11px]"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-200">{item.label}</span>
                <span className="font-mono text-slate-300">
                  {item.before.toFixed(1)} → {item.after.toFixed(1)}{" "}
                  <span
                    className={
                      !moved
                        ? "text-slate-500"
                        : item.delta < 0
                          ? "text-cyan-300"
                          : "text-emerald-300"
                    }
                  >
                    ({item.delta_pct >= 0 ? "+" : ""}
                    {item.delta_pct.toFixed(1)}%)
                  </span>
                </span>
              </div>
              <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full ${
                    !moved ? "bg-slate-600" : item.delta < 0 ? "bg-cyan-400" : "bg-emerald-400"
                  }`}
                  style={{ width: `${Math.max(moved ? 6 : 2, barWidth)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
