import { Activity, BarChart3, Cpu, Factory, Server, Upload, Zap } from "lucide-react";
import type { DatasetSummary, DomainType } from "../types/causal";

interface DomainSwitcherHeaderProps {
  presets: DatasetSummary[];
  activeDatasetId: string;
  activeTab: "twin" | "benchmarks";
  loading: boolean;
  onSelectDataset: (datasetId: string) => void;
  onSelectTab: (tab: "twin" | "benchmarks") => void;
  onOpenUpload: () => void;
}

function DomainIcon({ domain }: { domain: DomainType }) {
  if (domain === "manufacturing") return <Factory className="h-3.5 w-3.5" />;
  if (domain === "cloud") return <Server className="h-3.5 w-3.5" />;
  if (domain === "energy") return <Zap className="h-3.5 w-3.5" />;
  return <Activity className="h-3.5 w-3.5" />;
}

export function DomainSwitcherHeader({
  presets,
  activeDatasetId,
  activeTab,
  loading,
  onSelectDataset,
  onSelectTab,
  onOpenUpload,
}: DomainSwitcherHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 text-slate-950 shadow-lg shadow-cyan-500/20">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-white">CausalTwin</h1>
              <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                SNH-AI-01
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Causal Digital Twin · Root-Cause Discovery &amp; do()-Calculus Simulator
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/90 p-1">
            {presets.map((preset) => {
              const active = preset.dataset_id === activeDatasetId;
              return (
                <button
                  key={preset.dataset_id}
                  type="button"
                  disabled={loading}
                  onClick={() => {
                    onSelectTab("twin");
                    onSelectDataset(preset.dataset_id);
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    activeTab === "twin" && active
                      ? "bg-cyan-500 text-slate-950 shadow-sm"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  <DomainIcon domain={preset.domain} />
                  <span>{preset.title.replace(" Twin", "")}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => onSelectTab(activeTab === "benchmarks" ? "twin" : "benchmarks")}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
              activeTab === "benchmarks"
                ? "border-cyan-400 bg-cyan-500 text-slate-950"
                : "border-slate-700 bg-slate-900 text-slate-200 hover:border-cyan-500/50 hover:bg-slate-800"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Benchmarks
          </button>

          <button
            type="button"
            onClick={onOpenUpload}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:bg-slate-800"
          >
            <Upload className="h-3.5 w-3.5 text-cyan-400" />
            Upload CSV
          </button>
        </div>
      </div>
    </header>
  );
}
