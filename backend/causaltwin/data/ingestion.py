"""Heterogeneous time-series and discrete event alignment utilities."""

from typing import Any

import numpy as np
import pandas as pd

from causaltwin.schemas.telemetry import (
    DatasetSummary,
    EventRecord,
    SystemDataset,
    TelemetryRow,
)


def align_heterogeneous_streams(
    telemetry_records: list[dict[str, Any]],
    event_records: list[dict[str, Any]] | None = None,
    timestamp_col: str = "timestamp",
    freq: str = "1min",
) -> tuple[pd.DataFrame, list[EventRecord]]:
    """Align irregular multi-sensor telemetry and discrete events onto a uniform time grid."""
    if not telemetry_records:
        raise ValueError("telemetry_records cannot be empty")

    df = pd.DataFrame(telemetry_records)
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{timestamp_col}' in telemetry records")

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
    df = df.sort_values(timestamp_col).set_index(timestamp_col)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("Telemetry records must contain at least one numeric sensor column")

    aligned = df[numeric_cols].resample(freq).mean()
    aligned = aligned.interpolate(method="linear").ffill().bfill()

    normalized_events: list[EventRecord] = []
    event_index_map: dict[int, list[str]] = {}
    grid_index = aligned.index

    for ev in event_records or []:
        ev_ts = pd.to_datetime(ev[timestamp_col], utc=True)
        nearest_pos = int(np.argmin(np.abs((grid_index - ev_ts).total_seconds())))
        ev_type = str(ev.get("event_type", "system_event")).strip() or "system_event"
        event_index_map.setdefault(nearest_pos, []).append(ev_type)
        normalized_events.append(
            EventRecord(
                step=nearest_pos,
                timestamp=grid_index[nearest_pos].isoformat(),
                event_type=ev_type,
                target_node=ev.get("target_node"),
                magnitude=float(ev.get("magnitude", 1.0)),
                description=str(ev.get("description", "")),
            )
        )

    aligned["step"] = np.arange(len(aligned), dtype=int)
    aligned["events"] = [event_index_map.get(i, []) for i in range(len(aligned))]
    aligned["timestamp"] = [ts.isoformat() for ts in grid_index]
    return aligned.reset_index(drop=True), normalized_events


def dataset_to_dataframe(dataset: SystemDataset, include_event_flags: bool = True) -> pd.DataFrame:
    """Convert a SystemDataset into a clean numeric DataFrame for causal modeling."""
    records = [row.values for row in dataset.rows]
    df = pd.DataFrame(records)

    if include_event_flags and dataset.events:
        event_types = sorted({ev.event_type for ev in dataset.events})
        for ev_type in event_types:
            col_name = f"event_{ev_type}"
            flags = np.zeros(len(dataset.rows), dtype=float)
            for idx, row in enumerate(dataset.rows):
                if ev_type in row.events:
                    flags[idx] = 1.0
            df[col_name] = flags

    return df


def summarize_dataset(dataset: SystemDataset) -> DatasetSummary:
    """Create a compact summary view for API responses and UI selectors."""
    latest_prob = (
        float(dataset.rows[-1].failure_prob)
        if dataset.rows and dataset.rows[-1].failure_prob is not None
        else 0.0
    )
    return DatasetSummary(
        dataset_id=dataset.dataset_id,
        domain=dataset.domain,
        title=dataset.title,
        description=dataset.description,
        target_node=dataset.target_node,
        num_rows=len(dataset.rows),
        num_events=len(dataset.events),
        latest_failure_prob=latest_prob,
        variables=dataset.variables,
    )


def rows_from_aligned_dataframe(
    aligned_df: pd.DataFrame,
    target_node: str,
) -> list[TelemetryRow]:
    """Convert an aligned DataFrame back into validated TelemetryRow models."""
    reserved = {"step", "timestamp", "events"}
    sensor_cols = [c for c in aligned_df.columns if c not in reserved]
    rows: list[TelemetryRow] = []

    for idx, rec in aligned_df.iterrows():
        values = {col: round(float(rec[col]), 4) for col in sensor_cols}
        raw_target = float(values.get(target_node, 0.0))
        prob = float(np.clip(raw_target, 0.0, 1.0)) if 0.0 <= raw_target <= 1.0 else None
        rows.append(
            TelemetryRow(
                step=int(rec.get("step", idx)),
                timestamp=str(rec.get("timestamp", "")),
                values=values,
                failure_prob=prob,
                events=list(rec.get("events", [])),
            )
        )
    return rows
