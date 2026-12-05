# CausalTwin — AI That Discovers Why a System Is Failing

> **SpectoV Hackathon (`SNH-AI-01`)** · Dynamic Causal Digital Twin · Pearl `do()`-Calculus What-If Simulator · Minimum-Cost Intervention Engine

[![CausalTwin CI](https://github.com/ManojK664/SpectoV_SNH/actions/workflows/ci.yml/badge.svg)](https://github.com/ManojK664/SpectoV_SNH/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![React 18](https://img.shields.io/badge/frontend-React%2018%20%2B%20TypeScript-06b6d4)
![FastAPI](https://img.shields.io/badge/api-FastAPI%20%2B%20WebSocket-10b981)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Problem vs. CausalTwin Solution

Conventional ML models predict *correlation* $P(\text{Failure} \mid X)$, not *interventional causality* $P(\text{Failure} \mid do(X = x))$. When an exogenous demand surge or load spike drives both a true root cause and a downstream monitoring gauge, standard ML ranks the **spurious proxy** #1—leading operators to tweak knobs that produce **~0% real failure reduction**.

**CausalTwin** continuously constructs and updates a **Dynamic Structural Causal Model (SCM)** from heterogeneous sensor telemetry and discrete operational events:

| Hackathon Requirement (`SNH-AI-01`) | CausalTwin Implementation | Module |
|---|---|---|
| Ingest heterogeneous time-series & event data | Uniform timestamp resampling, linear gap interpolation, impulse event encoding, CSV/JSON upload | [`data/ingestion.py`](backend/causaltwin/data/ingestion.py), [`data/loader.py`](backend/causaltwin/data/loader.py) |
| Discover potential causal relationships | Time-lagged Granger-Ridge + innovation residuals + Fisher-$z$ PC conditional independence pruning | [`causal/discovery.py`](backend/causaltwin/causal/discovery.py) |
| Separate correlation from intervention causality | Side-by-side `CorrelationalBaseline` vs. `do()`-effect comparison exposing spurious proxy traps | [`causal/baseline.py`](backend/causaltwin/causal/baseline.py) |
| Simulate "what-if" interventions | Pearl `do(X = x)` graph surgery (severing incoming parent links) + 3-step counterfactual replay | [`causal/scm.py`](backend/causaltwin/causal/scm.py) |
| Predict downstream effect of interventions | Topological multi-step propagation across mediators with node-level $\Delta$ cascade breakdown | [`causal/scm.py`](backend/causaltwin/causal/scm.py) |
| Recommend smallest safe intervention | Constrained Pareto search over controllable bounds + intervention cost + residual bootstrap 95% CI | [`causal/optimizer.py`](backend/causaltwin/causal/optimizer.py), [`causal/explainer.py`](backend/causaltwin/causal/explainer.py) |

### Concrete Output Contrast

- **Conventional ML:** *"Cooling Fan RPM ($r = +0.95$) indicates 90.6% bearing failure probability."*
- **CausalTwin:** *"Reducing **Spindle Feed Rate by 16.1%** (to `106.08 mm/min`) propagates via `Tool Torque Friction → Bearing Temperature → Bearing Failure Risk`, cutting failure probability from **90.6% to 10.3%** (95% CI: 5.8%–17.8%), while adjusting **Cooling Fan RPM** produces **0.0 pp** real improvement."*

---

## Live Dashboard Showcase

### 1. Dynamic Causal Graph, Window Drift Scrubber & Recommendations
![CausalTwin Dashboard Overview](docs/assets/dashboard_overview.png)

### 2. Pearl `do()`-Calculus Graph Surgery & Counterfactual Replay
> Applying `do(Spindle Feed Rate -16.1%)` visually severs incoming confounder edges (`CUT do()`), propagates downstream deltas across mediators, and projects the dashed emerald counterfactual trajectory below the 15% safety threshold.

![CausalTwin What-If Intervention Simulation](docs/assets/whatif_simulation.png)

### 3. Verified Ground-Truth Benchmark Suite
![CausalTwin Validation Benchmarks](docs/assets/benchmarks_view.png)

---

## Verified Quantitative Benchmarks

Evaluated across all 4 ground-truth SCM scenarios (`canonical_scm`, `smart_manufacturing`, `cloud_microservices`, `energy_microgrid`) via [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) (committed in [`benchmarks/results.json`](benchmarks/results.json)):

| Benchmark Metric | CausalTwin | Naive Correlational ML |
|---|---|---|
| **Mean Structural Precision** | **97.7%** | — (no causal DAG) |
| **Mean Structural Edge F1** | **88.6%** (`SHD = 2.0`) | — |
| **Spurious Proxy Trap Avoided** | **100%** (4 / 4 domains) | 0% (ranked spurious proxy #1) |
| **Mean Oracle Failure Drop** | **63.7 pp** | 6.3 pp |
| **Mean Intervention Regret** (excess risk above 15%) | **0.0752** | 0.6176 |

---

## Multi-Domain Digital Twin Presets

| Preset ID | Domain | True Controllable Root Causes | Deceptive Spurious Proxy | Target Risk |
|---|---|---|---|---|
| `smart_manufacturing` | Smart CNC / Bearing | `spindle_feed_rate`, `lubrication_pressure` | `cooling_fan_rpm` | `bearing_failure_prob` |
| `cloud_microservices` | Cloud API & Postgres | `cache_eviction_rate`, `db_connection_pool` | `log_buffer_pct` | `service_outage_prob` |
| `energy_microgrid` | BESS & Substation | `battery_discharge_cap_pct`, `inverter_reactive_setpoint` | `harmonic_distortion_thd` | `grid_trip_prob` |

---

## Repository Structure

```text
SpectoV_SNH/
├── .github/workflows/ci.yml      # Automated backend (ruff + pytest) & frontend (tsc + vite) CI
├── backend/
│   ├── pyproject.toml            # uv / PEP 621 project configuration
│   ├── causaltwin/
│   │   ├── schemas/              # Pydantic v2 telemetry, event & causal contracts
│   │   ├── data/                 # Ground-truth SCM simulators & CSV/JSON alignment loaders
│   │   ├── causal/               # Discovery, SCM, counterfactuals, optimizer & explainer
│   │   └── api/                  # FastAPI REST + WebSocket/SSE service
│   └── tests/                    # 35 unit, oracle, regression, smoke & E2E API tests
├── frontend/                     # React 18 + TypeScript + Vite + Tailwind CSS dashboard
├── benchmarks/
│   ├── run_benchmarks.py         # Reproducible SHD, F1, proxy trap & regret evaluation
│   └── results.json              # Verified benchmark snapshot
├── docs/
│   ├── assets/                   # Live UI screenshots
│   ├── architecture.md           # Full-stack & sequence Mermaid diagrams
│   ├── math_formulation.md       # SCM, Fisher-z CI pruning & do()-calculus formulation
│   ├── demo_script.md            # 2-minute judge walkthrough script
│   └── submission_checklist.md   # Final verification checklist
├── scripts/dev.ps1               # One-command Windows dev launcher
├── Dockerfile & docker-compose.yml
├── CONTRIBUTING.md
└── LICENSE
```

---

## Quickstart

### Option 1 — One-Command Local Dev (Windows)
```powershell
.\scripts\dev.ps1
```

### Option 2 — Manual Full-Stack Launch
```bash
# Terminal 1: FastAPI Backend (Swagger UI at http://127.0.0.1:8000/docs)
cd backend
uv sync
uv run uvicorn causaltwin.api:app --reload --port 8000

# Terminal 2: React Dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev
```

### Option 3 — Docker Compose
```bash
docker compose up --build
```

### Run Verification Suites
```bash
# Backend lint + all 35 tests
cd backend
uv run ruff check causaltwin tests
uv run pytest -v

# Reproducible benchmark suite
uv run python ../benchmarks/run_benchmarks.py

# Frontend strict typecheck + production bundle
cd ../frontend
npm run typecheck
npm run build
```

---

## Core API Endpoints (`/api/v1`)

- `GET /health` — Service health & preset registry check
- `GET /api/v1/datasets/presets` · `GET /api/v1/datasets/{id}` · `POST /api/v1/datasets/upload-csv`
- `GET /api/v1/causal/graph/{id}` · `GET /api/v1/causal/timeline/{id}` · `GET /api/v1/causal/identifiability/{id}/{var}`
- `POST /api/v1/simulate/intervene` · `POST /api/v1/simulate/counterfactual`
- `GET /api/v1/recommend/interventions/{id}`
- `WS /api/v1/stream/telemetry/{id}` · `GET /api/v1/stream/events/{id}`
- `GET /api/v1/benchmark/summary`

---

## Roadmap Progress

- [x] **Day 1 (Dec 1):** Repository foundation, Pydantic v2 schemas, multi-domain SCM ground-truth simulators, heterogeneous stream alignment, CSV/JSON ingestion, divergence tests, CI workflow.
- [x] **Day 2 (Dec 2):** Lagged + contemporaneous causal graph discovery, dynamic drift detection, correlational baseline comparison, SCM `do()`-simulator, counterfactual engine, oracle alignment tests, math formulation docs.
- [x] **Day 3 (Dec 3):** Minimum-cost Pareto intervention optimizer, residual bootstrap confidence & backdoor identifiability layer, FastAPI REST & WebSocket/SSE backend, full API E2E test suite.
- [x] **Day 4 (Dec 4):** React + TypeScript + Tailwind Digital Twin UI, interactive Causal DAG with `do()`-surgery highlights, telemetry & counterfactual overlay, window scrubber, node inspector, frontend CI, and architecture docs.
- [x] **Day 5 (Dec 5):** What-If simulator controls & downstream cascade breakdown, Minimum-Cost Recommender cards, Correlation-vs-Causation proof table, Explanation layer, Live WebSocket streaming, `SHD`/`F1`/`Regret` benchmark suite + UI tab, ErrorBoundary, regression tests, vectorized bootstrap caching, `dev.ps1` & Docker setup.
- [x] **Day 6 (Dec 6):** Scenario E2E smoke tests, discovery precision/recall tuning (`88.6%` F1, `97.7%` Precision), UI spacing & contrast polish, live UI screenshots, winning README & judge demo script, clean-room audit, and `v1.0.0` release.
