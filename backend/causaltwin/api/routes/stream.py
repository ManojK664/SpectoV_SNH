"""Live WebSocket and Server-Sent Events (SSE) telemetry feeds for Digital Twin playback."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from causaltwin.api.state import state_store

router = APIRouter(prefix="/stream", tags=["streaming"])


def _build_stream_frame(
    dataset_id: str,
    step_idx: int,
    alert_threshold: float = 0.65,
) -> dict[str, Any]:
    entry = state_store.ensure_preset_loaded(dataset_id)
    row = entry.dataset.rows[step_idx]
    prob = float(row.failure_prob or 0.0)
    alert = prob >= alert_threshold

    frame: dict[str, Any] = {
        "dataset_id": dataset_id,
        "step": row.step,
        "timestamp": row.timestamp,
        "values": row.values,
        "failure_prob": prob,
        "events": row.events,
        "alert": alert,
        "recommended_action": None,
        "headline_insight": None,
    }

    if alert:
        rec = state_store.get_or_recommend(dataset_id)
        if rec.recommendations:
            frame["recommended_action"] = rec.recommendations[0].readable_action
            frame["headline_insight"] = rec.headline_insight
    return frame


@router.get("/snapshot/{dataset_id}")
def get_stream_snapshot(
    dataset_id: str,
    step: int = Query(default=-1),
    alert_threshold: float = Query(default=0.65, gt=0.0, lt=1.0),
) -> dict[str, Any]:
    """Return a single digital twin telemetry frame with optional auto-diagnosis."""
    try:
        entry = state_store.ensure_preset_loaded(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    n_rows = len(entry.dataset.rows)
    idx = n_rows + step if step < 0 else min(max(step, 0), n_rows - 1)
    return _build_stream_frame(dataset_id, idx, alert_threshold=alert_threshold)


@router.websocket("/telemetry/{dataset_id}")
async def stream_telemetry_ws(
    websocket: WebSocket,
    dataset_id: str,
    start_step: int = Query(default=240, ge=0),
    interval_ms: int = Query(default=250, ge=0, le=5000),
    max_frames: int = Query(default=60, ge=1, le=500),
    alert_threshold: float = Query(default=0.65, gt=0.0, lt=1.0),
) -> None:
    """Stream step-by-step telemetry and automatic causal intervention alerts over WebSocket."""
    try:
        entry = state_store.ensure_preset_loaded(dataset_id)
    except KeyError:
        await websocket.close(code=4404, reason=f"Unknown dataset '{dataset_id}'")
        return

    await websocket.accept()
    total_rows = len(entry.dataset.rows)
    begin = min(start_step, max(0, total_rows - 1))
    end = min(total_rows, begin + max_frames)

    try:
        for idx in range(begin, end):
            frame = _build_stream_frame(dataset_id, idx, alert_threshold=alert_threshold)
            await websocket.send_json(frame)
            if interval_ms > 0:
                await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return


@router.get("/events/{dataset_id}")
async def stream_telemetry_sse(
    dataset_id: str,
    start_step: int = Query(default=240, ge=0),
    interval_ms: int = Query(default=200, ge=0, le=5000),
    max_frames: int = Query(default=30, ge=1, le=200),
) -> StreamingResponse:
    """Stream live telemetry frames as Server-Sent Events (SSE)."""
    try:
        entry = state_store.ensure_preset_loaded(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    total_rows = len(entry.dataset.rows)
    begin = min(start_step, max(0, total_rows - 1))
    end = min(total_rows, begin + max_frames)

    async def event_generator() -> AsyncIterator[str]:
        for idx in range(begin, end):
            frame = _build_stream_frame(dataset_id, idx)
            yield f"data: {json.dumps(frame)}\n\n"
            if interval_ms > 0:
                await asyncio.sleep(interval_ms / 1000.0)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
