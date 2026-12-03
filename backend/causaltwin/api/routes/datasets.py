"""Dataset preset, telemetry retrieval, and CSV/JSON ingestion routes."""

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from causaltwin.api.state import state_store
from causaltwin.config import settings
from causaltwin.data import (
    list_scenarios,
    load_custom_csv,
    load_custom_json,
    simulate_scenario,
    summarize_dataset,
)
from causaltwin.schemas import DatasetSummary, EventRecord, TelemetryRow

router = APIRouter(prefix="/datasets", tags=["datasets"])


class DatasetDetailResponse(BaseModel):
    """Dataset summary bundled with recent telemetry rows and discrete events."""

    summary: DatasetSummary
    rows: list[TelemetryRow]
    events: list[EventRecord]


class JsonIngestRequest(BaseModel):
    """Structured JSON payload for heterogeneous telemetry & event ingestion."""

    dataset_id: str = Field(..., min_length=1)
    target_node: str = Field(..., min_length=1)
    title: str = "Custom JSON System"
    records: list[dict[str, Any]] = Field(..., min_length=20)
    events: list[dict[str, Any]] = Field(default_factory=list)
    controllable_cols: list[str] | None = None


@router.get("/presets", response_model=list[DatasetSummary])
def get_presets() -> list[DatasetSummary]:
    """List all built-in domain digital twin presets."""
    summaries: list[DatasetSummary] = []
    for spec in list_scenarios():
        entry = state_store.ensure_preset_loaded(
            spec.dataset_id,
            n_steps=settings.default_sample_count,
            seed=settings.default_seed,
        )
        summaries.append(summarize_dataset(entry.dataset))
    return summaries


@router.post("/preset/{preset_id}", response_model=DatasetSummary)
def load_preset(
    preset_id: str,
    n_steps: int = Query(default=400, ge=40, le=2000),
    seed: int = Query(default=42, ge=0),
) -> DatasetSummary:
    """Simulate and activate a built-in domain preset."""
    try:
        ds = simulate_scenario(preset_id, n_steps=n_steps, seed=seed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    entry = state_store.store_dataset(ds)
    return summarize_dataset(entry.dataset)


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset_detail(
    dataset_id: str,
    limit: int = Query(default=160, ge=10, le=1000),
) -> DatasetDetailResponse:
    """Fetch dataset metadata, recent telemetry rows, and aligned discrete events."""
    try:
        entry = state_store.ensure_preset_loaded(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    ds = entry.dataset
    recent_rows = ds.rows[-limit:]
    min_step = recent_rows[0].step if recent_rows else 0
    recent_events = [ev for ev in ds.events if ev.step >= min_step]
    return DatasetDetailResponse(
        summary=summarize_dataset(ds),
        rows=recent_rows,
        events=recent_events,
    )


@router.post("/upload-csv", response_model=DatasetSummary)
async def upload_csv_dataset(
    file: UploadFile = File(...),
    dataset_id: str = Form(...),
    target_node: str = Form(...),
    title: str = Form("Custom CSV System"),
    controllable_cols: str = Form(""),
    timestamp_col: str | None = Form(None),
    event_col: str | None = Form(None),
) -> DatasetSummary:
    """Upload and align a custom CSV telemetry + event dataset."""
    raw_bytes = await file.read()
    try:
        csv_text = raw_bytes.decode("utf-8")
        ctrl_list = (
            [c.strip() for c in controllable_cols.split(",") if c.strip()]
            if controllable_cols.strip()
            else None
        )
        ds = load_custom_csv(
            csv_content=csv_text,
            dataset_id=dataset_id,
            target_node=target_node,
            controllable_cols=ctrl_list,
            title=title,
            timestamp_col=timestamp_col or None,
            event_col=event_col or None,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entry = state_store.store_dataset(ds)
    return summarize_dataset(entry.dataset)


@router.post("/ingest-json", response_model=DatasetSummary)
def ingest_json_dataset(payload: JsonIngestRequest) -> DatasetSummary:
    """Ingest structured JSON telemetry records and discrete operational events."""
    try:
        ds = load_custom_json(
            records=payload.records,
            dataset_id=payload.dataset_id,
            target_node=payload.target_node,
            events=payload.events,
            controllable_cols=payload.controllable_cols,
            title=payload.title,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entry = state_store.store_dataset(ds)
    return summarize_dataset(entry.dataset)
