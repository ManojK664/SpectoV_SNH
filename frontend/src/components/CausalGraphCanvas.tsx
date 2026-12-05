import { useMemo } from "react";
import type {
  CausalEdge,
  CausalGraphResponse,
  CausalNode,
  NodeRole,
  SimulationResponse,
} from "../types/causal";

interface CausalGraphCanvasProps {
  graph: CausalGraphResponse | null;
  selectedNode: string | null;
  simulation?: SimulationResponse | null;
  onSelectNode: (name: string) => void;
}

const ROLE_STYLES: Record<
  NodeRole,
  { border: string; fill: string; badgeBg: string; badgeText: string; label: string }
> = {
  root_cause: {
    border: "#22d3ee",
    fill: "#083344",
    badgeBg: "#06b6d422",
    badgeText: "#67e8f9",
    label: "ROOT CAUSE",
  },
  confounder: {
    border: "#a78bfa",
    fill: "#2e1065",
    badgeBg: "#8b5cf622",
    badgeText: "#c4b5fd",
    label: "CONFOUNDER",
  },
  mediator: {
    border: "#60a5fa",
    fill: "#172554",
    badgeBg: "#3b82f622",
    badgeText: "#93c5fd",
    label: "MEDIATOR",
  },
  spurious_proxy: {
    border: "#f59e0b",
    fill: "#451a03",
    badgeBg: "#f59e0b22",
    badgeText: "#fcd34d",
    label: "SPURIOUS PROXY",
  },
  target: {
    border: "#fb7185",
    fill: "#4c0519",
    badgeBg: "#f43f5e22",
    badgeText: "#fda4af",
    label: "FAILURE TARGET",
  },
  observable: {
    border: "#64748b",
    fill: "#0f172a",
    badgeBg: "#64748b22",
    badgeText: "#cbd5e1",
    label: "OBSERVABLE",
  },
};

function computeLayeredPositions(
  nodes: CausalNode[],
  edges: CausalEdge[],
  targetNode: string
): Record<string, { x: number; y: number }> {
  const width = 940;
  const height = 460;
  const rankMap: Record<string, number> = {};

  for (const node of nodes) {
    if (node.name === targetNode || node.role === "target") rankMap[node.name] = 3;
    else if (node.role === "confounder" || node.role === "root_cause") rankMap[node.name] = 0;
    else if (node.role === "spurious_proxy") rankMap[node.name] = 2;
    else rankMap[node.name] = 1;
  }

  // Refine mediator depth using longest path from column 0
  for (let pass = 0; pass < 3; pass++) {
    for (const edge of edges) {
      if (edge.target === targetNode) continue;
      const srcRank = rankMap[edge.source] ?? 0;
      if ((rankMap[edge.target] ?? 1) <= srcRank) {
        rankMap[edge.target] = Math.min(2, srcRank + 1);
      }
    }
  }

  const columns: Record<number, CausalNode[]> = { 0: [], 1: [], 2: [], 3: [] };
  for (const node of nodes) {
    const col = rankMap[node.name] ?? 1;
    columns[col].push(node);
  }

  const colX = [115, 375, 635, 835];
  const positions: Record<string, { x: number; y: number }> = {};

  for (const colIdx of [0, 1, 2, 3]) {
    const items = columns[colIdx];
    if (items.length === 0) continue;
    const stepY = height / (items.length + 1);
    items.forEach((node, idx) => {
      positions[node.name] = {
        x: Math.min(width - 98, colX[colIdx]),
        y: Math.round(stepY * (idx + 1)),
      };
    });
  }

  return positions;
}

export function CausalGraphCanvas({
  graph,
  selectedNode,
  simulation = null,
  onSelectNode,
}: CausalGraphCanvasProps) {
  const positions = useMemo(() => {
    if (!graph) return {};
    return computeLayeredPositions(graph.nodes, graph.edges, graph.target_node);
  }, [graph]);

  const { intervenedSet, downstreamEdges, deltaMap } = useMemo(() => {
    const intSet = new Set(simulation?.interventions_applied.map((i) => i.variable) ?? []);
    const downEdges = new Set<string>();
    const dMap: Record<string, number> = {};

    for (const d of simulation?.node_deltas ?? []) {
      dMap[d.variable] = d.delta_pct;
    }

    if (graph && intSet.size > 0) {
      const queue = [...intSet];
      const visited = new Set(intSet);
      while (queue.length > 0) {
        const cur = queue.shift()!;
        for (const edge of graph.edges) {
          if (edge.source === cur) {
            downEdges.add(`${edge.source}->${edge.target}`);
            if (!visited.has(edge.target)) {
              visited.add(edge.target);
              queue.push(edge.target);
            }
          }
        }
      }
    }
    return { intervenedSet: intSet, downstreamEdges: downEdges, deltaMap: dMap };
  }, [graph, simulation]);

  if (!graph) {
    return (
      <div className="flex h-[440px] items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/60 text-sm text-slate-400">
        Discovering dynamic causal DAG...
      </div>
    );
  }

  const nodeW = 166;
  const nodeH = 66;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-white">Dynamic Causal Graph (DAG)</h2>
          <p className="text-xs text-slate-400">{graph.summary}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[10px] font-medium">
          {(["root_cause", "confounder", "mediator", "spurious_proxy", "target"] as NodeRole[]).map(
            (role) => (
              <span
                key={role}
                className="inline-flex items-center gap-1 rounded-full border px-2 py-0.5"
                style={{
                  borderColor: `${ROLE_STYLES[role].border}55`,
                  backgroundColor: ROLE_STYLES[role].badgeBg,
                  color: ROLE_STYLES[role].badgeText,
                }}
              >
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: ROLE_STYLES[role].border }}
                />
                {ROLE_STYLES[role].label}
              </span>
            )
          )}
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-800/80 bg-slate-950/90">
        <svg viewBox="0 0 940 460" className="h-[430px] w-full min-w-[760px]">
          <defs>
            <filter id="node-glow" x="-15%" y="-15%" width="130%" height="130%">
              <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#22d3ee" floodOpacity="0.35" />
            </filter>
            <marker
              id="arrow-pos"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
            </marker>
            <marker
              id="arrow-neg"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fb923c" />
            </marker>
          </defs>

          {graph.edges.map((edge) => {
            const p1 = positions[edge.source];
            const p2 = positions[edge.target];
            if (!p1 || !p2) return null;

            const startX = p1.x + (p2.x >= p1.x ? nodeW / 2 : -nodeW / 2);
            const endX = p2.x - (p2.x >= p1.x ? nodeW / 2 + 4 : -nodeW / 2 - 4);
            const midX = (startX + endX) / 2;
            const curveOffset = Math.abs(p1.y - p2.y) < 20 ? -24 : 0;
            const pathD = `M ${startX} ${p1.y} C ${midX} ${p1.y + curveOffset}, ${midX} ${p2.y + curveOffset}, ${endX} ${p2.y}`;

            const edgeKey = `${edge.source}->${edge.target}`;
            const isCutBySurgery = intervenedSet.has(edge.target);
            const isActiveCascade = !isCutBySurgery && downstreamEdges.has(edgeKey);
            const isPositive = edge.weight >= 0;
            const strokeColor = isCutBySurgery
              ? "#f43f5e"
              : isActiveCascade
                ? "#34d399"
                : isPositive
                  ? "#38bdf8"
                  : "#fb923c";
            const isHighlighted =
              isCutBySurgery ||
              isActiveCascade ||
              selectedNode === null ||
              edge.source === selectedNode ||
              edge.target === selectedNode;
            const strokeW = isActiveCascade
              ? 3.2
              : Math.min(3.5, 1.2 + Math.abs(edge.weight) * 2.4);

            const labelX = midX;
            const labelY = (p1.y + p2.y) / 2 + curveOffset * 0.65;

            return (
              <g
                key={edgeKey}
                opacity={isCutBySurgery ? 0.6 : isHighlighted ? 0.94 : 0.2}
              >
                <path
                  d={pathD}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={strokeW}
                  strokeDasharray={
                    isCutBySurgery
                      ? "3 4"
                      : isActiveCascade
                        ? "8 4"
                        : edge.lag > 0
                          ? "6 4"
                          : undefined
                  }
                  className={isActiveCascade ? "animate-causal-flow" : undefined}
                  markerEnd={isPositive ? "url(#arrow-pos)" : "url(#arrow-neg)"}
                />
                <rect
                  x={labelX - 30}
                  y={labelY - 9}
                  width={60}
                  height={16}
                  rx={4}
                  fill="#020617"
                  stroke={isCutBySurgery ? "#f43f5e88" : "#1e293b"}
                />
                <text
                  x={labelX}
                  y={labelY + 2}
                  textAnchor="middle"
                  fontSize="9"
                  fill={strokeColor}
                  fontFamily="monospace"
                >
                  {isCutBySurgery
                    ? "CUT do()"
                    : `${edge.weight >= 0 ? "+" : ""}${edge.weight.toFixed(2)}${
                        edge.lag > 0 ? ` L${edge.lag}` : ""
                      }`}
                </text>
              </g>
            );
          })}

          {graph.nodes.map((node) => {
            const pos = positions[node.name];
            if (!pos) return null;
            const style = ROLE_STYLES[node.role];
            const isSelected = selectedNode === node.name;
            const isIntervened = intervenedSet.has(node.name);
            const nodeDeltaPct = deltaMap[node.name];
            const formattedVal =
              node.role === "target"
                ? `${(node.current_value * 100).toFixed(1)}%`
                : `${node.current_value.toFixed(1)} ${node.unit}`.trim();

            return (
              <g
                key={node.name}
                transform={`translate(${pos.x - nodeW / 2}, ${pos.y - nodeH / 2})`}
                onClick={() => onSelectNode(node.name)}
                filter={isIntervened || isSelected ? "url(#node-glow)" : undefined}
                className="cursor-pointer transition-opacity"
              >
                <rect
                  width={nodeW}
                  height={nodeH}
                  rx={12}
                  fill={style.fill}
                  stroke={isIntervened ? "#34d399" : isSelected ? "#ffffff" : style.border}
                  strokeWidth={isIntervened || isSelected ? 2.4 : 1.5}
                  strokeDasharray={node.role === "spurious_proxy" ? "5 3" : undefined}
                />
                <text x={10} y={17} fontSize="9" fontWeight="700" fill={style.badgeText}>
                  {isIntervened ? "do() INTERVENED" : style.label}
                </text>
                <text x={10} y={35} fontSize="12" fontWeight="600" fill="#f8fafc">
                  {node.label.length > 21 ? `${node.label.slice(0, 19)}…` : node.label}
                </text>
                <text x={10} y={53} fontSize="10" fill="#cbd5e1" fontFamily="monospace">
                  {formattedVal}
                  {nodeDeltaPct !== undefined && Math.abs(nodeDeltaPct) >= 0.1
                    ? ` (${nodeDeltaPct >= 0 ? "+" : ""}${nodeDeltaPct.toFixed(1)}%)`
                    : ` · r=${node.correlation_with_target >= 0 ? "+" : ""}${node.correlation_with_target.toFixed(2)}`}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
