import { BookOpen, CheckCircle2, ShieldCheck } from "lucide-react";
import type {
  CausalGraphResponse,
  RecommendationResponse,
  SimulationResponse,
} from "../types/causal";

interface ExplanationLayerPanelProps {
  graph: CausalGraphResponse | null;
  recommendations: RecommendationResponse | null;
  simulation: SimulationResponse | null;
  sampleCount: number;
}

export function ExplanationLayerPanel({
  graph,
  recommendations,
  simulation,
  sampleCount,
}: ExplanationLayerPanelProps) {
  if (!graph) return null;

  const topRec = recommendations?.recommendations[0] ?? null;
  const activeNarrative =
    simulation?.explanation ?? topRec?.explanation ?? recommendations?.headline_insight ?? graph.summary;

  const confounders = graph.nodes.filter((n) => n.role === "confounder");
  const rootCauses = graph.nodes.filter((n) => n.role === "root_cause");
  const proxies = graph.nodes.filter((n) => n.role === "spurious_proxy");
  const isIdentifiable = simulation ? simulation.identifiable : true;
  const ciText = simulation
    ? `${(simulation.confidence_low * 100).toFixed(1)}% – ${(simulation.confidence_high * 100).toFixed(1)}%`
    : topRec
      ? `${(topRec.confidence_interval[0] * 100).toFixed(1)}% – ${(topRec.confidence_interval[1] * 100).toFixed(1)}%`
      : "—";

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm space-y-3">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-cyan-400" />
          <div>
            <h2 className="text-sm font-semibold text-white">
              Confidence &amp; Causal Explanation Layer
            </h2>
            <p className="text-[11px] text-slate-400">
              Identifiability audit, confounding adjustment, and plain-English decision rationale
            </p>
          </div>
        </div>
        <span
          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
            isIdentifiable
              ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
              : "border border-amber-500/30 bg-amber-500/15 text-amber-300"
          }`}
        >
          <ShieldCheck className="h-3 w-3" />
          {isIdentifiable ? "Backdoor Identifiable" : "Confounding Warning"}
        </span>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs leading-relaxed text-slate-200">
        {activeNarrative}
      </div>

      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 text-xs">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="text-[10px] text-slate-400">Sample Horizon</div>
          <div className="mt-0.5 font-mono font-semibold text-white">{sampleCount} steps</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="text-[10px] text-slate-400">95% Outcome CI</div>
          <div className="mt-0.5 font-mono font-semibold text-emerald-300">{ciText}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="text-[10px] text-slate-400">True Root Causes</div>
          <div className="mt-0.5 font-mono font-semibold text-cyan-300">
            {rootCauses.length} identified
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="text-[10px] text-slate-400">Spurious Proxies Rejected</div>
          <div className="mt-0.5 font-mono font-semibold text-amber-300">
            {proxies.length} filtered
          </div>
        </div>
      </div>

      {confounders.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400">
          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          <span>Adjusted confounders:</span>
          {confounders.map((c) => (
            <span
              key={c.name}
              className="rounded-md border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 text-[10px] text-violet-200"
            >
              {c.label}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
