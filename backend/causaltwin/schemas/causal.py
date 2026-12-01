"""Causal graph, intervention simulation, and explanation schemas."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from causaltwin.schemas.telemetry import NodeRole


class CausalEdge(BaseModel):
    """Directed causal link between two variables with lag and confidence metadata."""

    source: str
    target: str
    weight: float = Field(..., description="Standardized causal effect strength")
    lag: int = Field(default=0, ge=0, description="Time lag in steps (0 = contemporaneous)")
    p_value: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    edge_type: Literal["direct", "lagged", "confounded", "mediated"] = "direct"


class CausalNode(BaseModel):
    """Node inside the discovered dynamic causal graph."""

    name: str
    label: str
    role: NodeRole
    controllable: bool
    current_value: float
    baseline_mean: float
    unit: str = ""
    causal_effect_on_target: float = Field(
        default=0.0,
        description="Estimated total interventional effect on failure probability",
    )
    correlation_with_target: float = Field(
        default=0.0,
        description="Pearson observational correlation with failure probability",
    )


class CausalGraphResponse(BaseModel):
    """Full discovered dynamic causal representation for a time window."""

    dataset_id: str
    target_node: str
    window_start: int
    window_end: int
    nodes: list[CausalNode]
    edges: list[CausalEdge]
    drift_detected: bool = False
    drift_score: float = 0.0
    summary: str = ""


class InterventionSpec(BaseModel):
    """Single atomic do(X = x) intervention specification."""

    variable: str = Field(..., min_length=1)
    target_value: float | None = None
    delta_pct: float | None = Field(
        default=None,
        description="Percentage change relative to current value (e.g. -7.0 for -7%)",
    )

    @model_validator(mode="after")
    def require_target_or_delta(self) -> "InterventionSpec":
        if self.target_value is None and self.delta_pct is None:
            raise ValueError("InterventionSpec requires either target_value or delta_pct")
        return self


class SimulationRequest(BaseModel):
    """Request payload for what-if interventional or counterfactual simulation."""

    dataset_id: str
    interventions: list[InterventionSpec] = Field(..., min_length=1)
    horizon_steps: int = Field(default=30, ge=5, le=200)
    reference_step: int | None = Field(default=None, ge=0)


class NodeDelta(BaseModel):
    """Downstream change on a single node after applying do()-interventions."""

    variable: str
    label: str
    before: float
    after: float
    delta: float
    delta_pct: float


class SimulationResponse(BaseModel):
    """Predicted downstream effect and uncertainty of a what-if intervention."""

    dataset_id: str
    interventions_applied: list[InterventionSpec]
    baseline_failure_prob: float
    intervened_failure_prob: float
    failure_reduction_abs: float
    failure_reduction_rel_pct: float
    confidence_low: float
    confidence_high: float
    identifiable: bool = True
    node_deltas: list[NodeDelta]
    observed_trajectory: list[float]
    counterfactual_trajectory: list[float]
    explanation: str


class RecommendationItem(BaseModel):
    """Ranked actionable intervention candidate minimizing failure and cost."""

    rank: int = Field(..., ge=1)
    interventions: list[InterventionSpec]
    readable_action: str
    predicted_failure_prob: float
    failure_reduction_abs: float
    failure_reduction_rel_pct: float
    normalized_cost: float
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: tuple[float, float]
    causal_pathway: list[str]
    explanation: str


class CorrelationComparisonItem(BaseModel):
    """Contrasts naive correlational ranking against true causal intervention impact."""

    variable: str
    label: str
    correlation_score: float
    naive_rank: int
    estimated_do_effect: float
    causal_rank: int
    is_spurious_proxy: bool
    verdict: str


class RecommendationResponse(BaseModel):
    """Minimum-cost intervention recommendations plus correlation trap proof."""

    dataset_id: str
    current_failure_prob: float
    target_threshold: float
    recommendations: list[RecommendationItem]
    correlation_vs_causal: list[CorrelationComparisonItem]
    headline_insight: str
