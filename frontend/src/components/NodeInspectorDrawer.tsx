import { useEffect, useState } from "react";
import { ArrowDownRight, ArrowUpRight, CheckCircle, Info, ShieldAlert } from "lucide-react";
import { api } from "../api/client";
import type {
  CausalGraphResponse,
  IdentifiabilityReport,
  VariableMetadata,
} from "../types/causal";

interface NodeInspectorDrawerProps {
  datasetId: string;
  graph: CausalGraphResponse | null;
  variables: VariableMetadata[];
  selectedNode: string | null;
}

export function NodeInspectorDrawer({
  datasetId,
  graph,
  variables,
  selectedNode,
}: NodeInspectorDrawerProps) {
  const [identifiability, setIdentifiability] = useState<IdentifiabilityReport | null>(null);

  const node = graph?.nodes.find((n) => n.name === selectedNode) ?? null;
  const meta = variables.find((v) => v.name === selectedNode) ?? null;

  useEffect(() => {
    if (!datasetId || !selectedNode || !graph || selectedNode === graph.target_node) {
      setIdentifiability(null);
      return;
    }
    let cancelled = false;
    void api
      .getIdentifiability(datasetId, selectedNode)
      .then((res) => {
        if (!cancelled) setIdentifiability(res);
      })
      .catch(() => {
        if (!cancelled) setIdentifiability(null);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetId, selectedNode, graph]);

  if (!graph || !node) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 text-xs text-slate-400">
        Click any node in the Causal DAG to inspect its structural equation, parents, and backdoor identifiability.
      </div>
    );
  }

  const incoming = graph.edges.filter((e) => e.target === node.name);
  const outgoing = graph.edges.filter((e) => e.source === node.name);

  return (
    <aside className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-4">
      <div className="flex items-start justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <span className="text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
            Node Inspector · {node.role.replace("_", " ")}
          </span>
          <h3 className="mt-0.5 text-base font-semibold text-white">{node.label}</h3>
          {meta?.description && (
            <p className="mt-1 text-xs text-slate-400">{meta.description}</p>
          )}
        </div>
        <span
          className={`shrink-0 rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
            node.controllable
              ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
              : "border border-slate-700 bg-slate-800 text-slate-300"
          }`}
        >
          {node.controllable ? "Controllable Knob" : "Observable Only"}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2 text-xs">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] text-slate-400">Current Value</div>
          <div className="mt-0.5 font-mono font-semibold text-white">
            {node.role === "target"
              ? `${(node.current_value * 100).toFixed(1)}%`
              : `${node.current_value.toFixed(2)} ${node.unit}`.trim()}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] text-slate-400">Causal Path Effect</div>
          <div className="mt-0.5 font-mono font-semibold text-cyan-300">
            {node.causal_effect_on_target >= 0 ? "+" : ""}
            {node.causal_effect_on_target.toFixed(3)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="text-[10px] text-slate-400">Observational r</div>
          <div className="mt-0.5 font-mono font-semibold text-amber-300">
            {node.correlation_with_target >= 0 ? "+" : ""}
            {node.correlation_with_target.toFixed(3)}
          </div>
        </div>
      </div>

      <div>
        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          <ArrowDownRight className="h-3.5 w-3.5 text-cyan-400" />
          Structural Equation Parents ({incoming.length})
        </div>
        {incoming.length === 0 ? (
          <p className="rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2 text-xs text-slate-400">
            Exogenous root variable (no causal parents in discovered DAG).
          </p>
        ) : (
          <div className="space-y-1.5">
            {incoming.map((edge) => (
              <div
                key={`${edge.source}->${edge.target}`}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-1.5 text-xs"
              >
                <span className="text-slate-200">
                  {edge.source} {edge.lag > 0 ? `(t-${edge.lag})` : "(t)"}
                </span>
                <span className="font-mono text-cyan-300">
                  w={edge.weight >= 0 ? "+" : ""}
                  {edge.weight.toFixed(2)} · p={edge.p_value.toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div>
        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          <ArrowUpRight className="h-3.5 w-3.5 text-emerald-400" />
          Downstream Causal Targets ({outgoing.length})
        </div>
        {outgoing.length === 0 ? (
          <p className="rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2 text-xs text-slate-400">
            Terminal sink / leaf indicator (interventions here cannot propagate downstream).
          </p>
        ) : (
          <div className="flex flex-wrap gap-1.5">
            {outgoing.map((edge) => (
              <span
                key={`${edge.source}->${edge.target}`}
                className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1 text-[11px] text-slate-200"
              >
                → {edge.target} ({edge.weight >= 0 ? "+" : ""}
                {edge.weight.toFixed(2)})
              </span>
            ))}
          </div>
        )}
      </div>

      {identifiability && (
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-slate-200">
            {identifiability.identifiable ? (
              <CheckCircle className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
            )}
            <span>Backdoor Identifiability</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-400">{identifiability.rationale}</p>
        </div>
      )}

      {meta && meta.min_bound !== null && meta.max_bound !== null && (
        <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <Info className="h-3.5 w-3.5 text-slate-500" />
          Safe operating bounds: [{meta.min_bound}, {meta.max_bound}] {meta.unit}
        </div>
      )}
    </aside>
  );
}
