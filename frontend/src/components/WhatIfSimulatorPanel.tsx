import { useEffect, useState } from "react";
import { Play, RotateCcw, Sliders } from "lucide-react";
import { DownstreamCascadeTable } from "./DownstreamCascadeTable";
import type {
  CausalGraphResponse,
  InterventionSpec,
  SimulationResponse,
  VariableMetadata,
} from "../types/causal";

interface WhatIfSimulatorPanelProps {
  graph: CausalGraphResponse | null;
  variables: VariableMetadata[];
  simulation: SimulationResponse | null;
  simulating: boolean;
  onSimulate: (
    interventions: InterventionSpec[],
    mode: "intervene" | "counterfactual"
  ) => Promise<void>;
  onReset: () => void;
  externalPreset?: InterventionSpec[] | null;
}

export function WhatIfSimulatorPanel({
  graph,
  variables,
  simulation,
  simulating,
  onSimulate,
  onReset,
  externalPreset = null,
}: WhatIfSimulatorPanelProps) {
  const controllableVars = variables.filter(
    (v) => v.controllable && v.name !== graph?.target_node
  );
  const nodeMap = new Map((graph?.nodes ?? []).map((n) => [n.name, n]));

  const [values, setValues] = useState<Record<string, number>>({});
  const [mode, setMode] = useState<"intervene" | "counterfactual">("intervene");

  useEffect(() => {
    const initial: Record<string, number> = {};
    for (const v of controllableVars) {
      const node = nodeMap.get(v.name);
      initial[v.name] = node ? node.current_value : ((v.min_bound ?? 0) + (v.max_bound ?? 100)) / 2;
    }
    setValues(initial);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph?.dataset_id]);

  useEffect(() => {
    if (!externalPreset || externalPreset.length === 0) return;
    setValues((prev) => {
      const next = { ...prev };
      for (const spec of externalPreset) {
        if (spec.target_value !== null && spec.target_value !== undefined) {
          next[spec.variable] = spec.target_value;
        }
      }
      return next;
    });
  }, [externalPreset]);

  function handleReset() {
    const resetMap: Record<string, number> = {};
    for (const v of controllableVars) {
      const node = nodeMap.get(v.name);
      resetMap[v.name] = node ? node.current_value : 0;
    }
    setValues(resetMap);
    onReset();
  }

  function handleRun() {
    const specs: InterventionSpec[] = [];
    for (const v of controllableVars) {
      const cur = nodeMap.get(v.name)?.current_value ?? values[v.name];
      const nextVal = values[v.name];
      if (nextVal !== undefined && Math.abs(nextVal - cur) > 1e-3) {
        specs.push({ variable: v.name, target_value: Number(nextVal.toFixed(3)) });
      }
    }
    if (specs.length === 0 && controllableVars[0]) {
      const first = controllableVars[0];
      const cur = nodeMap.get(first.name)?.current_value ?? 0;
      specs.push({ variable: first.name, target_value: Number((cur * 0.9).toFixed(3)) });
    }
    void onSimulate(specs, mode);
  }

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-cyan-400" />
          <div>
            <h2 className="text-sm font-semibold text-white">What-If Intervention Simulator</h2>
            <p className="text-[11px] text-slate-400">
              Test Pearl do(X = x) graph surgery on controllable knobs vs. spurious proxies
            </p>
          </div>
        </div>

        <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => setMode("intervene")}
            className={`rounded-md px-2.5 py-1 font-medium ${
              mode === "intervene" ? "bg-cyan-500 text-slate-950" : "text-slate-400 hover:text-white"
            }`}
          >
            do() Forward
          </button>
          <button
            type="button"
            onClick={() => setMode("counterfactual")}
            className={`rounded-md px-2.5 py-1 font-medium ${
              mode === "counterfactual"
                ? "bg-cyan-500 text-slate-950"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Counterfactual Replay
          </button>
        </div>
      </div>

      <div className="space-y-3">
        {controllableVars.map((v) => {
          const node = nodeMap.get(v.name);
          const baseline = node?.current_value ?? 0;
          const val = values[v.name] ?? baseline;
          const min = v.min_bound ?? Math.min(baseline * 0.5, baseline - 10);
          const max = v.max_bound ?? Math.max(baseline * 1.5, baseline + 10);
          const step = Number(((max - min) / 100).toFixed(3)) || 0.1;
          const deltaPct = Math.abs(baseline) > 1e-6 ? ((val - baseline) / Math.abs(baseline)) * 100 : 0;
          const isProxy = node?.role === "spurious_proxy";

          return (
            <div
              key={v.name}
              className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-medium text-slate-100">{v.label}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                      isProxy
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-cyan-500/20 text-cyan-300"
                    }`}
                  >
                    {isProxy ? "Spurious Proxy" : "Root Cause"}
                  </span>
                </div>
                <span className="font-mono text-slate-200">
                  {val.toFixed(2)} {v.unit}{" "}
                  <span
                    className={
                      Math.abs(deltaPct) < 0.2
                        ? "text-slate-500"
                        : deltaPct < 0
                          ? "text-cyan-300"
                          : "text-emerald-300"
                    }
                  >
                    ({deltaPct >= 0 ? "+" : ""}
                    {deltaPct.toFixed(1)}%)
                  </span>
                </span>
              </div>

              <input
                type="range"
                min={min}
                max={max}
                step={step}
                value={val}
                onChange={(e) =>
                  setValues((prev) => ({ ...prev, [v.name]: Number(e.target.value) }))
                }
                className="w-full accent-cyan-400 cursor-pointer"
              />

              <div className="flex justify-between text-[10px] font-mono text-slate-500">
                <span>Min: {min.toFixed(1)}</span>
                <span>Current: {baseline.toFixed(1)}</span>
                <span>Max: {max.toFixed(1)}</span>
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex items-center gap-2">
        <button
          type="button"
          disabled={simulating || controllableVars.length === 0}
          onClick={handleRun}
          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
        >
          <Play className="h-3.5 w-3.5" />
          {simulating ? "Simulating do()..." : "Simulate What-If Intervention"}
        </button>
        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1 rounded-xl border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>
      </div>

      {simulation && (
        <div className="space-y-3">
          <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs space-y-1">
            <div className="flex items-center justify-between font-semibold">
              <span className="text-emerald-200">Predicted Outcome</span>
              <span className="font-mono text-emerald-300">
                {(simulation.baseline_failure_prob * 100).toFixed(1)}% →{" "}
                {(simulation.intervened_failure_prob * 100).toFixed(1)}%
              </span>
            </div>
            <p className="text-[11px] text-slate-200">{simulation.explanation}</p>
          </div>
          <DownstreamCascadeTable simulation={simulation} />
        </div>
      )}
    </section>
  );
}
