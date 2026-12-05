# CausalTwin — AI That Discovers Why a System Is Failing

> **SpectoV Hackathon (`SNH-AI-01`)** · Dynamic Causal Digital Twin · `do()`-Calculus What-If Simulator · Minimum-Cost Intervention Engine

[![CausalTwin CI](https://github.com/ManojK664/SpectoV_SNH/actions/workflows/ci.yml/badge.svg)](https://github.com/ManojK664/SpectoV_SNH/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Why Conventional ML Fails (and How CausalTwin Solves It)

Most predictive maintenance and AIOps models learn **observational correlation** $P(\text{Failure} \mid X)$, not **interventional causality** $P(\text{Failure} \mid do(X = x))$.

When a shared confounder (such as an order demand surge or traffic spike) drives both an upstream root cause and a downstream telemetry gauge, conventional ML ranks the **spurious proxy** near the top of feature importance.

**CausalTwin** builds and continuously updates a **Structural Causal Model (SCM)** from heterogeneous sensor time-series and discrete event logs, enabling:

1. **Dynamic Causal Graph Discovery** — Separates true root causes, mediators, confounders, and spurious proxies across time lags.
2. **Graph Surgery & `do()`-Calculus Simulation** — Evaluates counterfactual *"what-if"* interventions without retraining.
3. **Minimum-Cost Intervention Recommender** — Respects controllable vs. observable-only constraints to find the smallest safe adjustment that prevents failure.
4. **Confidence & Explanation Layer** — Reports uncertainty bounds, identifiability checks, and human-readable causal pathways.

### Example Output Contrast

- **Conventional ML:** *"Cooling Fan RPM (r = 0.80) indicates 82% bearing failure probability."*
- **CausalTwin:** *"Reducing Spindle Feed Rate by 7.5% is predicted to reduce bearing failure probability by 51.4% (95% CI: 44%–58%), while adjusting Cooling Fan RPM produces <2% improvement."*

---

## Domain Digital Twin Presets

| Preset ID | Domain | True Controllable Root Causes | Deceptive Spurious Proxy | Target Risk |
|---|---|---|---|---|
| `smart_manufacturing` | Smart CNC / Bearing | `spindle_feed_rate`, `lubrication_pressure` | `cooling_fan_rpm` | `bearing_failure_prob` |
| `cloud_microservices` | Cloud API & Postgres | `cache_eviction_rate`, `db_connection_pool` | `log_buffer_pct` | `service_outage_prob` |
| `energy_microgrid` | BESS & Substation | `battery_discharge_cap_pct`, `inverter_reactive_setpoint` | `harmonic_distortion_thd` | `grid_trip_prob` |

---

## Repository Structure

```text
SpectoV_SNH/
├── .github/workflows/ci.yml     # Automated backend & frontend CI pipeline
├── backend/
│   ├── pyproject.toml           # uv / PEP 621 project configuration
│   ├── causaltwin/
│   │   ├── schemas/             # Pydantic v2 telemetry & causal contracts
│   │   ├── data/                # Ground-truth SCM simulators & heterogeneous ingestion
│   │   ├── causal/              # Discovery, SCM, counterfactuals, optimizer & explainer
│   │   └── api/                 # FastAPI REST + WebSocket/SSE digital twin service
│   └── tests/                   # Schema, divergence, discovery, SCM, optimizer & E2E tests
├── frontend/                    # React + TypeScript + Vite + Tailwind dashboard
├── docs/
│   ├── architecture.md          # End-to-end system & UI architecture
│   └── math_formulation.md      # SCM, do()-calculus & counterfactual equations
├── LICENSE
└── README.md
```

---

## Quickstart (Full Stack)

```bash
# Option A — One-command Windows dev launcher
.\scripts\dev.ps1

# Option B — Docker Compose
docker compose up --build

# Option C — Manual (2 terminals)
# 1. Start the FastAPI backend (Swagger UI at http://127.0.0.1:8000/docs)
cd backend
uv sync
uv run uvicorn causaltwin.api:app --reload --port 8000

# 2. Start the React dashboard (http://localhost:5173)
cd ../frontend
npm install
npm run dev
```

---

## Verified Quantitative Benchmarks

Measured via `uv run --directory backend python ../benchmarks/run_benchmarks.py` across 4 ground-truth SCM domains (`canonical_scm`, `smart_manufacturing`, `cloud_microservices`, `energy_microgrid`):

| Metric | CausalTwin | Naive Correlational ML |
|---|---|---|
| Mean Structural Edge F1 | **83.8%** (`SHD = 3.0`) | — (no DAG) |
| Spurious Proxy Trap Avoided | **100%** (4 / 4 domains) | 0% (ranked proxy #1) |
| Mean Oracle Failure Reduction | **70.8 pp** | 6.3 pp |
| Mean Intervention Regret (above 15% target) | **0.0061** | 0.6176 |

---

## Roadmap Progress

- [x] **Day 1 (Dec 1):** Repository foundation, Pydantic v2 schemas, multi-domain SCM ground-truth simulators, heterogeneous stream alignment, CSV/JSON ingestion, divergence tests, CI workflow.
- [x] **Day 2 (Dec 2):** Lagged + contemporaneous causal graph discovery, dynamic drift detection, correlational baseline comparison, SCM `do()`-simulator, counterfactual engine, oracle alignment tests, math formulation docs.
- [x] **Day 3 (Dec 3):** Minimum-cost Pareto intervention optimizer, residual bootstrap confidence & backdoor identifiability layer, FastAPI REST & WebSocket/SSE backend, full API E2E test suite.
- [x] **Day 4 (Dec 4):** React + TypeScript + Tailwind Digital Twin UI, interactive Causal DAG with `do()`-surgery highlights, telemetry & counterfactual overlay, window scrubber, node inspector, frontend CI, and architecture docs.
- [x] **Day 5 (Dec 5):** What-If simulator controls & downstream cascade breakdown, Minimum-Cost Recommender cards, Correlation-vs-Causation proof table, Explanation layer, Live WebSocket streaming, `SHD`/`F1`/`Regret` benchmark suite + UI tab, ErrorBoundary, regression tests, vectorized bootstrap caching, `dev.ps1` & Docker setup.
- [ ] **Day 6 (Dec 6):** End-to-end polish, screenshots, clean-room verification, and `v1.0.0` release.
