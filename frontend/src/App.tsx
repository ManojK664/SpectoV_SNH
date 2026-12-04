import { useState } from "react";
import { CausalGraphCanvas } from "./components/CausalGraphCanvas";
import { CausalWindowScrubber } from "./components/CausalWindowScrubber";
import { CsvUploadModal } from "./components/CsvUploadModal";
import { DomainSwitcherHeader } from "./components/DomainSwitcherHeader";
import { NodeInspectorDrawer } from "./components/NodeInspectorDrawer";
import { StatusOverviewBar } from "./components/StatusOverviewBar";
import { TelemetryStreamChart } from "./components/TelemetryStreamChart";
import { useCausalTwin } from "./hooks/useCausalTwin";

export default function App() {
  const twin = useCausalTwin("smart_manufacturing");
  const [uploadOpen, setUploadOpen] = useState(false);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <DomainSwitcherHeader
        presets={twin.presets}
        activeDatasetId={twin.activeDatasetId}
        loading={twin.loading}
        onSelectDataset={(id) => void twin.selectDataset(id)}
        onOpenUpload={() => setUploadOpen(true)}
      />

      <main className="mx-auto max-w-[1440px] space-y-5 px-4 py-5 sm:px-6">
        {twin.error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            {twin.error}
          </div>
        )}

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
          </div>

          <div className="space-y-5 lg:col-span-4">
            <NodeInspectorDrawer
              datasetId={twin.activeDatasetId}
              graph={twin.graph}
              variables={twin.detail?.summary.variables ?? []}
              selectedNode={twin.selectedNode}
            />
          </div>
        </div>
      </main>

      <CsvUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={twin.refreshAfterUpload}
      />
    </div>
  );
}
