"""Minimum-cost intervention recommendation and correlation-vs-causal routes."""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from causaltwin.api.state import state_store
from causaltwin.config import settings
from causaltwin.schemas import RecommendationResponse

router = APIRouter(prefix="/recommend", tags=["recommendations"])


class RecommendationQuery(BaseModel):
    """Parameters for custom threshold or horizon intervention optimization."""

    dataset_id: str = Field(..., min_length=1)
    target_threshold: float = Field(default=settings.target_failure_threshold, gt=0.0, lt=1.0)
    horizon_steps: int = Field(default=25, ge=5, le=120)
    top_k: int = Field(default=4, ge=1, le=8)


@router.get("/interventions/{dataset_id}", response_model=RecommendationResponse)
def get_recommendations(
    dataset_id: str,
    target_threshold: float = Query(default=settings.target_failure_threshold, gt=0.0, lt=1.0),
    horizon_steps: int = Query(default=25, ge=5, le=120),
    top_k: int = Query(default=4, ge=1, le=8),
) -> RecommendationResponse:
    """Compute Pareto-ranked minimum-cost interventions and correlation-trap contrast."""
    try:
        return state_store.get_or_recommend(
            dataset_id=dataset_id,
            target_threshold=target_threshold,
            horizon_steps=horizon_steps,
            top_k=top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/interventions", response_model=RecommendationResponse)
def post_recommendations(payload: RecommendationQuery) -> RecommendationResponse:
    """POST variant for querying recommendations with custom threshold & horizon."""
    try:
        return state_store.get_or_recommend(
            dataset_id=payload.dataset_id,
            target_threshold=payload.target_threshold,
            horizon_steps=payload.horizon_steps,
            top_k=payload.top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
