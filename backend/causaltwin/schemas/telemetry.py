"""Telemetry, discrete event, and variable metadata schemas."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class DomainType(str, Enum):
    """Supported digital twin operational domains."""

    MANUFACTURING = "manufacturing"
    CLOUD = "cloud"
    ENERGY = "energy"
    CUSTOM = "custom"


class NodeRole(str, Enum):
    """Causal role classification of a system variable relative to failure."""

    ROOT_CAUSE = "root_cause"
    MEDIATOR = "mediator"
    CONFOUNDER = "confounder"
    SPURIOUS_PROXY = "spurious_proxy"
    TARGET = "target"
    OBSERVABLE = "observable"


class VariableMetadata(BaseModel):
    """Metadata describing a continuous sensor, operational knob, or event channel."""

    name: str = Field(..., min_length=1, description="Canonical identifier of the variable")
    label: str = Field(..., min_length=1, description="Human-readable display name")
    unit: str = Field(default="", description="Physical or logical measurement unit")
    controllable: bool = Field(
        default=False,
        description="Whether operators can directly intervene on this variable",
    )
    min_bound: float | None = Field(default=None, description="Safe operational minimum")
    max_bound: float | None = Field(default=None, description="Safe operational maximum")
    intervention_cost: float = Field(
        default=1.0,
        gt=0.0,
        description="Relative operational cost per normalized unit of intervention",
    )
    description: str = Field(default="", description="Domain description of the variable")
    true_role: NodeRole | None = Field(
        default=None,
        description="Optional ground-truth causal role for benchmark validation",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> "VariableMetadata":
        if (
            self.min_bound is not None
            and self.max_bound is not None
            and self.min_bound > self.max_bound
        ):
            raise ValueError(
                f"min_bound ({self.min_bound}) cannot exceed max_bound ({self.max_bound}) "
                f"for variable '{self.name}'"
            )
        return self


class EventRecord(BaseModel):
    """Discrete operational or fault event aligned with telemetry steps."""

    step: int = Field(..., ge=0)
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    event_type: str = Field(..., min_length=1)
    target_node: str | None = Field(default=None)
    magnitude: float = Field(default=1.0)
    description: str = Field(default="")


class TelemetryRow(BaseModel):
    """Single time-aligned observation across continuous sensors and active events."""

    step: int = Field(..., ge=0)
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    values: dict[str, float] = Field(default_factory=dict)
    failure_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    events: list[str] = Field(default_factory=list)


class SystemDataset(BaseModel):
    """Complete heterogeneous dataset ingested into the CausalTwin engine."""

    dataset_id: str = Field(..., min_length=1)
    domain: DomainType = Field(default=DomainType.CUSTOM)
    title: str = Field(..., min_length=1)
    description: str = Field(default="")
    target_node: str = Field(..., min_length=1)
    variables: list[VariableMetadata] = Field(..., min_length=2)
    rows: list[TelemetryRow] = Field(..., min_length=10)
    events: list[EventRecord] = Field(default_factory=list)
    ground_truth_edges: list[dict[str, Any]] | None = Field(default=None)


class DatasetSummary(BaseModel):
    """Compact summary returned after dataset load or preset selection."""

    dataset_id: str
    domain: DomainType
    title: str
    description: str
    target_node: str
    num_rows: int
    num_events: int
    latest_failure_prob: float
    variables: list[VariableMetadata]
