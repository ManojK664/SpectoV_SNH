export type DomainType = "manufacturing" | "cloud" | "energy" | "custom";

export type NodeRole =
  | "root_cause"
  | "mediator"
  | "confounder"
  | "spurious_proxy"
  | "target"
  | "observable";

export interface VariableMetadata {
  name: string;
  label: string;
  unit: string;
  controllable: boolean;
  min_bound: number | null;
  max_bound: number | null;
  intervention_cost: number;
  description: string;
  true_role?: NodeRole | null;
}

export interface EventRecord {
  step: number;
  timestamp: string;
  event_type: string;
  target_node: string | null;
  magnitude: number;
  description: string;
}

export interface TelemetryRow {
  step: number;
  timestamp: string;
  values: Record<string, number>;
  failure_prob: number | null;
  events: string[];
}

export interface DatasetSummary {
  dataset_id: string;
  domain: DomainType;
  title: string;
  description: string;
  target_node: string;
  num_rows: number;
  num_events: number;
  latest_failure_prob: number;
  variables: VariableMetadata[];
}

export interface DatasetDetailResponse {
  summary: DatasetSummary;
  rows: TelemetryRow[];
  events: EventRecord[];
}

export interface CausalEdge {
  source: string;
  target: string;
  weight: number;
  lag: number;
  p_value: number;
  confidence: number;
  edge_type: "direct" | "lagged" | "confounded" | "mediated";
}

export interface CausalNode {
  name: string;
  label: string;
  role: NodeRole;
  controllable: boolean;
  current_value: number;
  baseline_mean: number;
  unit: string;
  causal_effect_on_target: number;
  correlation_with_target: number;
}

export interface CausalGraphResponse {
  dataset_id: string;
  target_node: string;
  window_start: number;
  window_end: number;
  nodes: CausalNode[];
  edges: CausalEdge[];
  drift_detected: boolean;
  drift_score: number;
  summary: string;
}

export interface IdentifiabilityReport {
  treatment: string;
  target: string;
  identifiable: boolean;
  adjustment_set: string[];
  backdoor_paths: string[][];
  rationale: string;
}

export interface InterventionSpec {
  variable: string;
  target_value?: number | null;
  delta_pct?: number | null;
}

export interface NodeDelta {
  variable: string;
  label: string;
  before: number;
  after: number;
  delta: number;
  delta_pct: number;
}

export interface SimulationResponse {
  dataset_id: string;
  interventions_applied: InterventionSpec[];
  baseline_failure_prob: number;
  intervened_failure_prob: number;
  failure_reduction_abs: number;
  failure_reduction_rel_pct: number;
  confidence_low: number;
  confidence_high: number;
  identifiable: boolean;
  node_deltas: NodeDelta[];
  observed_trajectory: number[];
  counterfactual_trajectory: number[];
  explanation: string;
}

export interface RecommendationItem {
  rank: number;
  interventions: InterventionSpec[];
  readable_action: string;
  predicted_failure_prob: number;
  failure_reduction_abs: number;
  failure_reduction_rel_pct: number;
  normalized_cost: number;
  confidence_score: number;
  confidence_interval: [number, number];
  causal_pathway: string[];
  explanation: string;
}

export interface CorrelationComparisonItem {
  variable: string;
  label: string;
  correlation_score: number;
  naive_rank: number;
  estimated_do_effect: number;
  causal_rank: number;
  is_spurious_proxy: boolean;
  verdict: string;
}

export interface RecommendationResponse {
  dataset_id: string;
  current_failure_prob: number;
  target_threshold: number;
  recommendations: RecommendationItem[];
  correlation_vs_causal: CorrelationComparisonItem[];
  headline_insight: string;
}

export interface BenchmarkScenarioResult {
  dataset_id: string;
  title: string;
  domain: string;
  precision: number;
  recall: number;
  edge_f1: number;
  shd: number;
  naive_top_pick: string;
  naive_fell_into_proxy_trap: boolean;
  naive_oracle_reduction_pp: number;
  causal_top_action: string;
  causal_oracle_reduction_pp: number;
  causal_predicted_prob: number;
  oracle_after_causal_prob: number;
  naive_regret: number;
  causal_regret: number;
  runtime_ms: number;
}

export interface BenchmarkSummaryStats {
  mean_precision: number;
  mean_recall: number;
  mean_edge_f1: number;
  mean_shd: number;
  proxy_trap_avoided_rate: number;
  mean_causal_reduction_pp: number;
  mean_naive_reduction_pp: number;
  mean_causal_regret: number;
  mean_naive_regret: number;
}

export interface BenchmarkReport {
  summary: BenchmarkSummaryStats;
  scenarios: BenchmarkScenarioResult[];
}
