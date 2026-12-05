import type {
  BenchmarkReport,
  CausalGraphResponse,
  DatasetDetailResponse,
  DatasetSummary,
  IdentifiabilityReport,
  InterventionSpec,
  RecommendationResponse,
  SimulationResponse,
} from "../types/causal";

const API_BASE = "/api/v1";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Keep generic HTTP error message when body is not JSON
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  listPresets(): Promise<DatasetSummary[]> {
    return requestJson<DatasetSummary[]>(`${API_BASE}/datasets/presets`);
  },

  getDatasetDetail(datasetId: string, limit = 160): Promise<DatasetDetailResponse> {
    return requestJson<DatasetDetailResponse>(
      `${API_BASE}/datasets/${encodeURIComponent(datasetId)}?limit=${limit}`
    );
  },

  uploadCsv(formData: FormData): Promise<DatasetSummary> {
    return requestJson<DatasetSummary>(`${API_BASE}/datasets/upload-csv`, {
      method: "POST",
      body: formData,
    });
  },

  getCausalGraph(
    datasetId: string,
    windowStart?: number,
    windowEnd?: number
  ): Promise<CausalGraphResponse> {
    const params = new URLSearchParams();
    if (windowStart !== undefined) params.set("window_start", String(windowStart));
    if (windowEnd !== undefined) params.set("window_end", String(windowEnd));
    const qs = params.toString();
    return requestJson<CausalGraphResponse>(
      `${API_BASE}/causal/graph/${encodeURIComponent(datasetId)}${qs ? `?${qs}` : ""}`
    );
  },

  getCausalTimeline(
    datasetId: string,
    windowSize = 160,
    stepSize = 80
  ): Promise<CausalGraphResponse[]> {
    return requestJson<CausalGraphResponse[]>(
      `${API_BASE}/causal/timeline/${encodeURIComponent(
        datasetId
      )}?window_size=${windowSize}&step_size=${stepSize}`
    );
  },

  getIdentifiability(datasetId: string, variable: string): Promise<IdentifiabilityReport> {
    return requestJson<IdentifiabilityReport>(
      `${API_BASE}/causal/identifiability/${encodeURIComponent(
        datasetId
      )}/${encodeURIComponent(variable)}`
    );
  },

  simulateIntervention(
    datasetId: string,
    interventions: InterventionSpec[],
    horizonSteps = 25,
    mode: "intervene" | "counterfactual" = "intervene"
  ): Promise<SimulationResponse> {
    return requestJson<SimulationResponse>(`${API_BASE}/simulate/${mode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: datasetId,
        interventions,
        horizon_steps: horizonSteps,
      }),
    });
  },

  getRecommendations(datasetId: string, targetThreshold = 0.15): Promise<RecommendationResponse> {
    return requestJson<RecommendationResponse>(
      `${API_BASE}/recommend/interventions/${encodeURIComponent(
        datasetId
      )}?target_threshold=${targetThreshold}`
    );
  },

  getBenchmarkSummary(): Promise<BenchmarkReport> {
    return requestJson<BenchmarkReport>(`${API_BASE}/benchmark/summary`);
  },
};
