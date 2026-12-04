import { Clock, TrendingUp } from "lucide-react";
import type { CausalGraphResponse } from "../types/causal";

interface CausalWindowScrubberProps {
  timeline: CausalGraphResponse[];
  activeWindowIdx: number | null;
  onSelectWindowIndex: (index: number | null) => void;
}

export function CausalWindowScrubber({
  timeline,
  activeWindowIdx,
  onSelectWindowIndex,
}: CausalWindowScrubberProps) {
  if (timeline.length === 0) return null;

  const currentIdx = activeWindowIdx ?? timeline.length;
  const activeGraph =
    activeWindowIdx !== null && timeline[activeWindowIdx] ? timeline[activeWindowIdx] : null;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Clock className="h-4 w-4 text-cyan-400" />
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Dynamic Causal Window Scrubber
            </h3>
            <p className="text-[11px] text-slate-400">
              {activeGraph
                ? `Inspecting window [${activeGraph.window_start}, ${activeGraph.window_end}) · ${activeGraph.edges.length} edges · Drift D=${activeGraph.drift_score.toFixed(2)}`
                : "Viewing Full-Horizon Causal DAG (drag or click a regime window to inspect drift)"}
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => onSelectWindowIndex(null)}
          className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
            activeWindowIdx === null
              ? "bg-cyan-500 text-slate-950"
              : "border border-slate-700 text-slate-300 hover:bg-slate-800"
          }`}
        >
          Full Horizon
        </button>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {timeline.map((win, idx) => {
          const isActive = currentIdx === idx;
          return (
            <button
              key={`${win.window_start}-${win.window_end}`}
              type="button"
              onClick={() => onSelectWindowIndex(idx)}
              className={`flex flex-col rounded-xl border p-2.5 text-left transition ${
                isActive
                  ? "border-cyan-400 bg-cyan-500/15"
                  : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-300">
                <span>
                  [{win.window_start}–{win.window_end})
                </span>
                {win.drift_detected && (
                  <span className="inline-flex items-center gap-0.5 rounded bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-amber-300">
                    <TrendingUp className="h-2.5 w-2.5" />
                    DRIFT
                  </span>
                )}
              </div>
              <div className="mt-1 text-[11px] text-slate-400">
                {win.edges.length} links · D={win.drift_score.toFixed(2)}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
