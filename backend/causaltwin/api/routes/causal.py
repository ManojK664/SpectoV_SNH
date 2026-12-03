"""Dynamic causal discovery, windowing, and backdoor identifiability routes."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from causaltwin.api.state import state_store
from causaltwin.causal import (
    check_backdoor_identifiability,
    discover_causal_graph,
    discover_dynamic_causal_timeline,
)
from causaltwin.config import settings
from causaltwin.schemas import CausalGraphResponse

router = APIRouter(prefix="/causal", tags=["causal"])


class DiscoverGraphRequest(BaseModel):
    """Parameters for explicit causal discovery over a telemetry window."""

    dataset_id: str = Field(..., min_length=1)
    window_start: int | None = Field(default=None, ge=0)
    window_end: int | None = Field(default=None, ge=1)
    max_lag: int = Field(default=2, ge=1, le=5)
    alpha: float = Field(default=settings.significance_alpha, gt=0.0, lt=0.5)
    compare_baseline: bool = True


class IdentifiabilityResponse(BaseModel):
    """Pearl backdoor criterion assessment returned to the UI."""

    treatment: str
    target: str
    identifiable: bool
    adjustment_set: list[str]
    backdoor_paths: list[list[str]]
    rationale: str


@router.post("/discover", response_model=CausalGraphResponse)
def run_discovery(payload: DiscoverGraphRequest) -> CausalGraphResponse:
    """Discover or refresh the dynamic causal DAG for a dataset window."""
    try:
        entry = state_store.ensure_preset_loaded(payload.dataset_id)
        graph = discover_causal_graph(
            entry.dataset,
            window_start=payload.window_start,
            window_end=payload.window_end,
            max_lag=payload.max_lag,
            alpha=payload.alpha,
            compare_baseline=payload.compare_baseline,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.window_start is None and payload.window_end is None:
        entry.graph = graph
        entry.scm = None
        entry.recommendations = None
    return graph


@router.get("/graph/{dataset_id}", response_model=CausalGraphResponse)
def get_causal_graph(
    dataset_id: str,
    window_start: int | None = Query(default=None, ge=0),
    window_end: int | None = Query(default=None, ge=1),
    max_lag: int = Query(default=2, ge=1, le=5),
    compare_baseline: bool = Query(default=True),
) -> CausalGraphResponse:
    """Retrieve the cached or windowed causal DAG for a dataset."""
    try:
        return state_store.get_or_discover_graph(
            dataset_id=dataset_id,
            window_start=window_start,
            window_end=window_end,
            max_lag=max_lag,
            compare_baseline=compare_baseline,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/timeline/{dataset_id}", response_model=list[CausalGraphResponse])
def get_causal_timeline(
    dataset_id: str,
    window_size: int = Query(default=160, ge=40, le=500),
    step_size: int = Query(default=80, ge=20, le=250),
    max_lag: int = Query(default=2, ge=1, le=4),
) -> list[CausalGraphResponse]:
    """Return sliding-window causal graphs tracking edge weights and regime drift."""
    try:
        entry = state_store.ensure_preset_loaded(dataset_id)
        return discover_dynamic_causal_timeline(
            entry.dataset,
            window_size=window_size,
            step_size=step_size,
            max_lag=max_lag,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/identifiability/{dataset_id}/{variable}", response_model=IdentifiabilityResponse)
def get_identifiability(dataset_id: str, variable: str) -> IdentifiabilityResponse:
    """Assess Pearl backdoor identifiability for intervening on a given variable."""
    try:
        graph = state_store.get_or_discover_graph(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    report = check_backdoor_identifiability(graph, treatment=variable)
    return IdentifiabilityResponse(**asdict(report))
