import { useMemo, useState } from "react";
import type {
  EventRecord,
  SimulationResponse,
  TelemetryRow,
  VariableMetadata,
} from "../types/causal";

interface TelemetryStreamChartProps {
  rows: TelemetryRow[];
  events: EventRecord[];
  variables: VariableMetadata[];
  selectedNode: string | null;
  simulation?: SimulationResponse | null;
}

function buildPolyline(
  points: { x: number; y: number }[]
): string {
  return points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
}

export function TelemetryStreamChart({
  rows,
  events,
  variables,
  selectedNode,
  simulation = null,
}: TelemetryStreamChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const selectedMeta = useMemo(() => {
    const fallback = variables.find((v) => v.controllable) ?? variables[0];
    if (!selectedNode) return fallback ?? null;
    return variables.find((v) => v.name === selectedNode) ?? fallback ?? null;
  }, [variables, selectedNode]);

  const chart = useMemo(() => {
    if (rows.length === 0) return null;
    const width = 880;
    const height = 240;
    const padL = 44;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const toX = (i: number) =>
      padL + (rows.length <= 1 ? 0 : (i / (rows.length - 1)) * plotW);
    const toY = (pct01: number) =>
      padT + (1 - Math.min(1, Math.max(0, pct01))) * plotH;

    const riskPoints = rows.map((r, i) => ({
      x: toX(i),
      y: toY(r.failure_prob ?? 0),
    }));

    let counterfactualPoints: { x: number; y: number }[] = [];
    let cfStartOffset = 0;
    if (simulation && simulation.counterfactual_trajectory.length > 0) {
      const cf = simulation.counterfactual_trajectory;
      cfStartOffset = Math.max(0, rows.length - cf.length);
      const sliced = cf.slice(cf.length - (rows.length - cfStartOffset));
      counterfactualPoints = sliced.map((val, offset) => ({
        x: toX(cfStartOffset + offset),
        y: toY(val),
      }));
    }

    let sensorPoints: { x: number; y: number }[] = [];
    if (selectedMeta && selectedMeta.name !== "failure_prob") {
      const vals = rows.map((r) => r.values[selectedMeta.name] ?? 0);
      const minV = Math.min(...vals);
      const maxV = Math.max(...vals);
      const span = Math.max(maxV - minV, 1e-6);
      sensorPoints = vals.map((v, i) => ({
        x: toX(i),
        y: toY((v - minV) / span),
      }));
    }

    const firstStep = rows[0].step;
    const lastStep = rows[rows.length - 1].step;
    const stepSpan = Math.max(lastStep - firstStep, 1);
    const eventMarkers = events
      .filter((ev) => ev.step >= firstStep && ev.step <= lastStep)
      .map((ev) => ({
        ...ev,
        x: padL + ((ev.step - firstStep) / stepSpan) * plotW,
      }));

    return {
      width,
      height,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      toX,
      toY,
      riskPoints,
      counterfactualPoints,
      cfStartOffset,
      sensorPoints,
      eventMarkers,
    };
  }, [rows, events, selectedMeta, simulation]);

  if (!chart || rows.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/60 text-sm text-slate-400">
        Waiting for telemetry stream...
      </div>
    );
  }

  const activeRow =
    hoverIdx !== null && rows[hoverIdx] ? rows[hoverIdx] : rows[rows.length - 1];

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-white">
            Heterogeneous Telemetry &amp; Discrete Event Stream
          </h2>
          <p className="text-xs text-slate-400">
            Step #{activeRow.step} · Failure Risk:{" "}
            <span className="font-mono text-rose-300">
              {((activeRow.failure_prob ?? 0) * 100).toFixed(1)}%
            </span>
            {selectedMeta && (
              <>
                {" · "}
                {selectedMeta.label}:{" "}
                <span className="font-mono text-cyan-300">
                  {(activeRow.values[selectedMeta.name] ?? 0).toFixed(2)} {selectedMeta.unit}
                </span>
              </>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          <span className="inline-flex items-center gap-1.5 text-rose-300">
            <span className="h-0.5 w-4 bg-rose-400" />
            Observed Failure Risk
          </span>
          {chart.counterfactualPoints.length > 0 && (
            <span className="inline-flex items-center gap-1.5 text-emerald-300">
              <span className="h-0.5 w-4 border-t-2 border-dashed border-emerald-400" />
              What-If Counterfactual
            </span>
          )}
          {selectedMeta && (
            <span className="inline-flex items-center gap-1.5 text-cyan-300">
              <span className="h-0.5 w-4 bg-cyan-400" />
              {selectedMeta.label} (scaled)
            </span>
          )}
          <span className="inline-flex items-center gap-1.5 text-amber-300">
            <span className="h-3 w-0.5 border-l border-dashed border-amber-400" />
            Discrete Events
          </span>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-800/80 bg-slate-950/80 p-2">
        <svg
          viewBox={`0 0 ${chart.width} ${chart.height}`}
          className="h-56 w-full min-w-[680px]"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * chart.width;
            const frac = (relX - chart.padL) / chart.plotW;
            const idx = Math.round(
              Math.min(1, Math.max(0, frac)) * (rows.length - 1)
            );
            setHoverIdx(idx);
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
            const y = chart.toY(tick);
            return (
              <g key={tick}>
                <line
                  x1={chart.padL}
                  x2={chart.width - chart.padR}
                  y1={y}
                  y2={y}
                  stroke="#1e293b"
                  strokeDasharray="3 3"
                />
                <text
                  x={chart.padL - 8}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="10"
                  fill="#64748b"
                  fontFamily="monospace"
                >
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          })}

          <line
            x1={chart.padL}
            x2={chart.width - chart.padR}
            y1={chart.toY(0.15)}
            y2={chart.toY(0.15)}
            stroke="#10b981"
            strokeOpacity={0.45}
            strokeDasharray="5 4"
          />
          <text
            x={chart.width - chart.padR - 4}
            y={chart.toY(0.15) - 4}
            textAnchor="end"
            fontSize="9"
            fill="#34d399"
          >
            Safe Target (15%)
          </text>

          {chart.eventMarkers.map((ev, idx) => (
            <g key={`${ev.step}-${idx}`}>
              <line
                x1={ev.x}
                x2={ev.x}
                y1={chart.padT}
                y2={chart.height - chart.padB}
                stroke="#f59e0b"
                strokeOpacity={0.65}
                strokeDasharray="4 3"
              />
              <rect
                x={ev.x - 42}
                y={chart.padT + 2}
                width={84}
                height={15}
                rx={4}
                fill="#451a03"
                stroke="#f59e0b88"
              />
              <text
                x={ev.x}
                y={chart.padT + 12}
                textAnchor="middle"
                fontSize="8.5"
                fill="#fcd34d"
              >
                {ev.event_type}
              </text>
            </g>
          ))}

          {chart.sensorPoints.length > 0 && (
            <polyline
              fill="none"
              stroke="#22d3ee"
              strokeWidth={1.6}
              strokeOpacity={0.7}
              points={buildPolyline(chart.sensorPoints)}
            />
          )}

          <polyline
            fill="none"
            stroke="#fb7185"
            strokeWidth={2.3}
            points={buildPolyline(chart.riskPoints)}
          />

          {chart.counterfactualPoints.length > 1 && (
            <polyline
              fill="none"
              stroke="#34d399"
              strokeWidth={2.6}
              strokeDasharray="6 4"
              points={buildPolyline(chart.counterfactualPoints)}
            />
          )}

          {hoverIdx !== null && chart.riskPoints[hoverIdx] && (
            <g>
              <line
                x1={chart.riskPoints[hoverIdx].x}
                x2={chart.riskPoints[hoverIdx].x}
                y1={chart.padT}
                y2={chart.height - chart.padB}
                stroke="#94a3b8"
                strokeOpacity={0.4}
              />
              <circle
                cx={chart.riskPoints[hoverIdx].x}
                cy={chart.riskPoints[hoverIdx].y}
                r={4}
                fill="#fb7185"
                stroke="#ffffff"
                strokeWidth={1.5}
              />
            </g>
          )}
        </svg>
      </div>
    </div>
  );
}
