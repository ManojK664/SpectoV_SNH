"""CSV and JSON custom dataset loaders with schema validation and controllability metadata."""

import io
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.data.ingestion import align_heterogeneous_streams, rows_from_aligned_dataframe
from causaltwin.schemas.telemetry import (
    DomainType,
    EventRecord,
    NodeRole,
    SystemDataset,
    VariableMetadata,
)

_EXOGENOUS_HINTS = ("ambient", "external", "demand", "traffic", "weather", "load")


def _infer_controllable(col_name: str, target_node: str, explicit: set[str] | None) -> bool:
    if col_name == target_node:
        return False
    if explicit is not None:
        return col_name in explicit
    lowered = col_name.lower()
    return not any(hint in lowered for hint in _EXOGENOUS_HINTS)


def _build_variables_metadata(
    df: pd.DataFrame,
    sensor_cols: list[str],
    target_node: str,
    controllable_cols: set[str] | None,
) -> list[VariableMetadata]:
    variables: list[VariableMetadata] = []
    for col in sensor_cols:
        series = df[col].astype(float)
        col_min = float(series.min())
        col_max = float(series.max())
        span = max(col_max - col_min, 1e-3)
        is_target = col == target_node
        controllable = _infer_controllable(col, target_node, controllable_cols)
        variables.append(
            VariableMetadata(
                name=col,
                label=col.replace("_", " ").title(),
                unit="prob" if is_target else "",
                controllable=controllable,
                min_bound=0.0 if is_target else round(col_min - 0.15 * span, 3),
                max_bound=1.0 if is_target else round(col_max + 0.15 * span, 3),
                intervention_cost=1.0,
                true_role=NodeRole.TARGET if is_target else NodeRole.OBSERVABLE,
                description=f"Ingested telemetry channel '{col}'.",
            )
        )
    return variables


def load_custom_csv(
    csv_content: str,
    dataset_id: str,
    target_node: str,
    controllable_cols: list[str] | None = None,
    title: str = "Custom System Dataset",
    timestamp_col: str | None = None,
    event_col: str | None = None,
) -> SystemDataset:
    """Parse, validate, and align a heterogeneous CSV telemetry file into a SystemDataset."""
    if not csv_content or not csv_content.strip():
        raise ValueError("CSV payload is empty")

    raw_df = pd.read_csv(io.StringIO(csv_content))
    if len(raw_df) < 20:
        raise ValueError(
            f"Expected at least 20 telemetry rows for causal discovery, got {len(raw_df)}"
        )

    if target_node not in raw_df.columns:
        raise ValueError(f"Target node '{target_node}' not found in CSV columns")

    ts_col = timestamp_col if (timestamp_col and timestamp_col in raw_df.columns) else None
    if ts_col is None and "timestamp" in raw_df.columns:
        ts_col = "timestamp"

    if ts_col is None:
        base_dt = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
        raw_df["timestamp"] = [
            (base_dt + timedelta(minutes=i)).isoformat() for i in range(len(raw_df))
        ]
        ts_col = "timestamp"

    event_records: list[dict[str, Any]] = []
    if event_col and event_col in raw_df.columns:
        for _, row in raw_df.iterrows():
            ev_val = row[event_col]
            if pd.notna(ev_val) and str(ev_val).strip():
                event_records.append(
                    {
                        "timestamp": row[ts_col],
                        "event_type": str(ev_val).strip(),
                    }
                )

    numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_node not in numeric_cols:
        raise ValueError(f"Target node '{target_node}' must be numeric")
    if len(numeric_cols) < 2:
        raise ValueError("Dataset must contain at least 2 numeric columns (features + target)")

    telemetry_records = raw_df[[ts_col, *numeric_cols]].to_dict(orient="records")
    aligned_df, normalized_events = align_heterogeneous_streams(
        telemetry_records=telemetry_records,
        event_records=event_records,
        timestamp_col=ts_col,
    )

    explicit_ctrl = set(controllable_cols) if controllable_cols is not None else None
    variables = _build_variables_metadata(aligned_df, numeric_cols, target_node, explicit_ctrl)
    rows = rows_from_aligned_dataframe(aligned_df, target_node=target_node)

    return SystemDataset(
        dataset_id=dataset_id,
        domain=DomainType.CUSTOM,
        title=title,
        description=(
            f"Custom CSV dataset ({len(rows)} aligned steps, {len(numeric_cols)} variables)."
        ),
        target_node=target_node,
        variables=variables,
        rows=rows,
        events=normalized_events,
    )


def load_custom_json(
    records: list[dict[str, Any]],
    dataset_id: str,
    target_node: str,
    events: list[dict[str, Any]] | None = None,
    controllable_cols: list[str] | None = None,
    title: str = "Custom JSON Telemetry",
    timestamp_col: str = "timestamp",
) -> SystemDataset:
    """Validate and ingest structured JSON telemetry and discrete event payloads."""
    if len(records) < 20:
        raise ValueError(f"Expected at least 20 telemetry records, got {len(records)}")

    enriched_records: list[dict[str, Any]] = []
    base_dt = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
    for idx, rec in enumerate(records):
        copy = dict(rec)
        if timestamp_col not in copy:
            copy[timestamp_col] = (base_dt + timedelta(minutes=idx)).isoformat()
        enriched_records.append(copy)

    aligned_df, normalized_events = align_heterogeneous_streams(
        telemetry_records=enriched_records,
        event_records=events,
        timestamp_col=timestamp_col,
    )
    sensor_cols = [c for c in aligned_df.columns if c not in {"step", "timestamp", "events"}]
    if target_node not in sensor_cols:
        raise ValueError(f"Target node '{target_node}' missing or non-numeric in JSON records")

    explicit_ctrl = set(controllable_cols) if controllable_cols is not None else None
    variables = _build_variables_metadata(aligned_df, sensor_cols, target_node, explicit_ctrl)
    rows = rows_from_aligned_dataframe(aligned_df, target_node=target_node)

    event_models: list[EventRecord] = normalized_events
    return SystemDataset(
        dataset_id=dataset_id,
        domain=DomainType.CUSTOM,
        title=title,
        description=f"Custom JSON dataset ({len(rows)} aligned steps).",
        target_node=target_node,
        variables=variables,
        rows=rows,
        events=event_models,
    )
