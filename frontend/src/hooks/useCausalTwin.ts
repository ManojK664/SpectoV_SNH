import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  CausalGraphResponse,
  DatasetDetailResponse,
  DatasetSummary,
  InterventionSpec,
  RecommendationResponse,
  SimulationResponse,
} from "../types/causal";

export interface CausalTwinState {
  presets: DatasetSummary[];
  activeDatasetId: string;
  detail: DatasetDetailResponse | null;
  graph: CausalGraphResponse | null;
  timeline: CausalGraphResponse[];
  activeWindowIdx: number | null;
  recommendations: RecommendationResponse | null;
  simulation: SimulationResponse | null;
  simulationMode: "intervene" | "counterfactual";
  selectedNode: string | null;
  loading: boolean;
  simulating: boolean;
  error: string | null;
  selectDataset: (datasetId: string) => Promise<void>;
  refreshAfterUpload: (summary: DatasetSummary) => Promise<void>;
  selectWindowIndex: (index: number | null) => void;
  setSelectedNode: (nodeName: string | null) => void;
  runSimulation: (
    interventions: InterventionSpec[],
    mode?: "intervene" | "counterfactual"
  ) => Promise<void>;
  clearSimulation: () => void;
}

export function useCausalTwin(initialDatasetId = "smart_manufacturing"): CausalTwinState {
  const [presets, setPresets] = useState<DatasetSummary[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState(initialDatasetId);
  const [detail, setDetail] = useState<DatasetDetailResponse | null>(null);
  const [graph, setGraph] = useState<CausalGraphResponse | null>(null);
  const [timeline, setTimeline] = useState<CausalGraphResponse[]>([]);
  const [activeWindowIdx, setActiveWindowIdx] = useState<number | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [simulationMode, setSimulationMode] = useState<"intervene" | "counterfactual">("intervene");
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [simulating, setSimulating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDatasetBundle = useCallback(async (datasetId: string) => {
    setLoading(true);
    setError(null);
    setSimulation(null);
    setActiveWindowIdx(null);
    try {
      const [detailRes, graphRes, timelineRes, recRes] = await Promise.all([
        api.getDatasetDetail(datasetId, 160),
        api.getCausalGraph(datasetId),
        api.getCausalTimeline(datasetId, 160, 80),
        api.getRecommendations(datasetId),
      ]);
      setActiveDatasetId(datasetId);
      setDetail(detailRes);
      setGraph(graphRes);
      setTimeline(timelineRes);
      setRecommendations(recRes);
      const topRoot = graphRes.nodes.find((n) => n.role === "root_cause");
      setSelectedNode(topRoot ? topRoot.name : graphRes.target_node);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load digital twin state");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        const list = await api.listPresets();
        setPresets(list.filter((p) => p.dataset_id !== "canonical_scm"));
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unable to fetch domain presets");
      }
      await loadDatasetBundle(initialDatasetId);
    })();
  }, [initialDatasetId, loadDatasetBundle]);

  const refreshAfterUpload = useCallback(
    async (summary: DatasetSummary) => {
      setPresets((prev) => {
        const filtered = prev.filter((p) => p.dataset_id !== summary.dataset_id);
        return [...filtered, summary];
      });
      await loadDatasetBundle(summary.dataset_id);
    },
    [loadDatasetBundle]
  );

  const runSimulation = useCallback(
    async (
      interventions: InterventionSpec[],
      mode: "intervene" | "counterfactual" = "intervene"
    ) => {
      if (interventions.length === 0) return;
      setSimulating(true);
      setSimulationMode(mode);
      setError(null);
      try {
        const sim = await api.simulateIntervention(activeDatasetId, interventions, 25, mode);
        setSimulation(sim);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Simulation failed");
      } finally {
        setSimulating(false);
      }
    },
    [activeDatasetId]
  );

  const clearSimulation = useCallback(() => {
    setSimulation(null);
  }, []);

  const displayedGraph =
    activeWindowIdx !== null && timeline[activeWindowIdx] ? timeline[activeWindowIdx] : graph;

  return {
    presets,
    activeDatasetId,
    detail,
    graph: displayedGraph,
    timeline,
    activeWindowIdx,
    recommendations,
    simulation,
    simulationMode,
    selectedNode,
    loading,
    simulating,
    error,
    selectDataset: loadDatasetBundle,
    refreshAfterUpload,
    selectWindowIndex: setActiveWindowIdx,
    setSelectedNode,
    runSimulation,
    clearSimulation,
  };
}
