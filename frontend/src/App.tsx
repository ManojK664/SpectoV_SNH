import { useEffect, useRef, useState } from "react";
import { BenchmarkView } from "./components/BenchmarkView";
import { CausalGraphCanvas } from "./components/CausalGraphCanvas";
import { CausalWindowScrubber } from "./components/CausalWindowScrubber";
import { CorrelationVsCausalCard } from "./components/CorrelationVsCausalCard";
import { CsvUploadModal } from "./components/CsvUploadModal";
import { DomainSwitcherHeader } from "./components/DomainSwitcherHeader";
import { ExplanationLayerPanel } from "./components/ExplanationLayerPanel";
import { InterventionRecommender } from "./components/InterventionRecommender";
import { LiveStreamPanel } from "./components/LiveStreamPanel";
import { NodeInspectorDrawer } from "./components/NodeInspectorDrawer";
import { StatusOverviewBar } from "./components/StatusOverviewBar";
import { TelemetryStreamChart } from "./components/TelemetryStreamChart";
import { WhatIfSimulatorPanel } from "./components/WhatIfSimulatorPanel";
import { useCausalTwin } from "./hooks/useCausalTwin";
import type { InterventionSpec } from "./types/causal";

export default function App() {
  const params = new URLSearchParams(window.location.search);
  const initialDataset = params.get("dataset") || "smart_manufacturing";
  const initialTab = params.get("tab") === "benchmarks" ? "benchmarks" : "twin";
  const autoSim = params.get("autoSim") === "1";

  const twin = useCausalTwin(initialDataset);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<"twin" | "benchmarks">(initialTab);
  const [simPreset, setSimPreset] = useState<InterventionSpec[] | null>(null);
  const autoAppliedRef = useRef(false);

  useEffect(() => {
    if (
      autoSim &&
      !autoAppliedRef.current &&
      twin.recommendations &&
      twin.recommendations.recommendations.length > 0
    ) {
      autoAppliedRef.current = true;
      const topSpecs = twin.recommendations.recommendations[0].interventions;
      setSimPreset(topSpecs);
      void twin.runSimulation(topSpecs, "intervene");
    }
  }, [autoSim, twin]);

  function handleApplyRecommendation(interventions: InterventionSpec[]) {
    setSimPreset(interventions);
    void twin.runSimulation(interventions, "intervene");
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <DomainSwitcherHeader
        presets={twin.presets}
        activeDatasetId={twin.activeDatasetId}
        activeTab={activeTab}
        loading={twin.loading}
        onSelectDataset={(id) => {
          setSimPreset(null);
          void twin.selectDataset(id);
        }}
        onSelectTab={setActiveTab}
        onOpenUpload={() => setUploadOpen(true)}
      />

      <main className="mx-auto max-w-[1440px] space-y-5 px-4 py-5 sm:px-6">
        {twin.error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            {twin.error}
          </div>
        )}

        {twin.loading && activeTab === "twin" ? (
          <div className="grid grid-cols-1 gap-4 animate-pulse">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {[0, 1, 2, 3].map((i) => (
                <div
                  key={i}
                  className="h-24 rounded-2xl border border-slate-800 bg-slate-900/70"
                />
              ))}
            </div>
            <div className="h-[420px] rounded-2xl border border-slate-800 bg-slate-900/70" />
          </div>
        ) : activeTab === "benchmarks" ? (
          <BenchmarkView />
        ) : (
          <>
            <StatusOverviewBar
              summary={twin.detail?.summary ?? null}
              graph={twin.graph}
              recommendations={twin.recommendations}
              simulation={twin.simulation}
            />

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-5 lg:col-span-8">
                <CausalGraphCanvas
                  graph={twin.graph}
                  selectedNode={twin.selectedNode}
                  simulation={twin.simulation}
                  onSelectNode={twin.setSelectedNode}
                />

                <CausalWindowScrubber
                  timeline={twin.timeline}
                  activeWindowIdx={twin.activeWindowIdx}
                  onSelectWindowIndex={twin.selectWindowIndex}
                />

                <TelemetryStreamChart
                  rows={twin.detail?.rows ?? []}
                  events={twin.detail?.events ?? []}
                  variables={twin.detail?.summary.variables ?? []}
                  selectedNode={twin.selectedNode}
                  simulation={twin.simulation}
                />

                <CorrelationVsCausalCard recommendations={twin.recommendations} />

                <ExplanationLayerPanel
                  graph={twin.graph}
                  recommendations={twin.recommendations}
                  simulation={twin.simulation}
                  sampleCount={twin.detail?.summary.num_rows ?? 0}
                />
              </div>

              <div className="space-y-5 lg:col-span-4">
                <WhatIfSimulatorPanel
                  graph={twin.graph}
                  variables={twin.detail?.summary.variables ?? []}
                  simulation={twin.simulation}
                  simulating={twin.simulating}
                  onSimulate={twin.runSimulation}
                  onReset={() => {
                    setSimPreset(null);
                    twin.clearSimulation();
                  }}
                  externalPreset={simPreset}
                />

                <InterventionRecommender
                  recommendations={twin.recommendations}
                  onApply={handleApplyRecommendation}
                />

                <LiveStreamPanel datasetId={twin.activeDatasetId} />

                <NodeInspectorDrawer
                  datasetId={twin.activeDatasetId}
                  graph={twin.graph}
                  variables={twin.detail?.summary.variables ?? []}
                  selectedNode={twin.selectedNode}
                />
              </div>
            </div>
          </>
        )}
      </main>

      <CsvUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={twin.refreshAfterUpload}
      />
    </div>
  );
}
