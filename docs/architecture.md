# CausalTwin System Architecture

CausalTwin separates **observational telemetry ingestion**, **dynamic causal graph discovery**, **Pearl `do()`-calculus simulation**, and **interactive operator decision support** into clean decoupled layers.

---

## High-Level Architecture

```mermaid
flowchart TB
    subgraph Ingestion["1. Heterogeneous Data & Domain Layer"]
        SIM["Multi-Domain SCM Simulators\n(Manufacturing · Cloud · Energy)"]
        CSV["CSV / JSON Alignment Loader\n(Resampling · Event Impulse Encoding)"]
    end

    subgraph Engine["2. CausalTwin Core AI Engine (Python)"]
        DISC["Dynamic Causal Discovery\n(Lagged Granger-Ridge + PC CI Pruning + Drift)"]
        SCM["Structural Causal Model\n(Topological Equations + Logit Target Head)"]
        DO["do()-Calculus & Counterfactual Engine\n(Graph Surgery + Abduction-Action-Prediction)"]
        OPT["Pareto Intervention Optimizer\n(Bounds + Controllability + Cost Minimization)"]
        EXP["Confidence & Explanation Layer\n(Residual Bootstrap 95% CI + Backdoor Check)"]
    end

    subgraph API["3. FastAPI Service Layer (/api/v1)"]
        REST["REST Endpoints\n(/datasets · /causal · /simulate · /recommend)"]
        WS["Live Telemetry Stream\n(WebSocket + SSE Auto-Diagnosis)"]
    end

    subgraph UI["4. Digital Twin Dashboard (React + TypeScript)"]
        DAG["Interactive Causal DAG Canvas\n(Role Badges · do()-Surgery Cut Visualization)"]
        CHART["Telemetry & Counterfactual Overlay\n(Discrete Events + Dashed What-If Curve)"]
        SIMUI["What-If Simulator & Proxy Trap View\n(Day 5 Controls & Benchmark Suite)"]
    end

    SIM --> DISC
    CSV --> DISC
    DISC --> SCM
    SCM --> DO
    DO --> OPT
    OPT --> EXP
    EXP --> REST
    SCM --> WS
    REST --> DAG
    REST --> CHART
    REST --> SIMUI
    WS --> CHART
```

---

## Frontend Component Architecture (`frontend/src/`)

| Module | Responsibility |
|---|---|
| `types/causal.ts` | Strict TypeScript mirrors of FastAPI Pydantic v2 contracts |
| `api/client.ts` | Typed REST client for datasets, discovery, simulation, and recommendations |
| `hooks/useCausalTwin.ts` | Central digital twin state hook managing presets, window scrubbing, and simulations |
| `components/DomainSwitcherHeader.tsx` | Domain preset switcher (`smart_manufacturing`, `cloud_microservices`, `energy_microgrid`) and CSV trigger |
| `components/CsvUploadModal.tsx` | Custom heterogeneous CSV upload with target & controllability mapping |
| `components/StatusOverviewBar.tsx` | Live KPI bar for failure risk, verified root cause, drift score, and smallest mitigation |
| `components/CausalGraphCanvas.tsx` | Layered SVG DAG with role badges, edge weights/lags, and `do()` surgery cut highlights |
| `components/CausalWindowScrubber.tsx` | Sliding-window regime selector displaying evolving edge count & drift score |
| `components/TelemetryStreamChart.tsx` | Multi-series telemetry + discrete event markers + dashed counterfactual overlay |
| `components/NodeInspectorDrawer.tsx` | Node parent/child structural equations, causal vs. correlation contrast, and backdoor report |

---

## Local Full-Stack Development

```powershell
# Terminal 1 — Backend API (http://127.0.0.1:8000)
cd backend
uv sync
uv run uvicorn causaltwin.api:app --reload --port 8000

# Terminal 2 — Frontend Dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev
```

Vite automatically proxies `/api/*` and `/health` requests (including WebSockets) to `http://127.0.0.1:8000`.
