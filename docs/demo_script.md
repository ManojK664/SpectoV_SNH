# CausalTwin — 2-Minute Judge Demo Walkthrough

Use this step-by-step script to validate every `SNH-AI-01` requirement in the live dashboard:

1. **Launch Full Stack (`.\scripts\dev.ps1`):**
   - Open `http://localhost:5173` (ensure `uvicorn` is running on port `8000`).

2. **Dynamic Causal Discovery & Regime Drift (`Smart CNC Spindle & Bearing`):**
   - Point out the top KPI bar: **Current Failure Risk (90.6%)**, **Regime Drift Alert (`D=0.58`)**, and **Verified Primary Root Cause (`Spindle Feed Rate`)**.
   - Click windows in the **Dynamic Causal Window Scrubber** (`[0–160)` → `[240–400)`) to show causal edge weights shifting as the fault regime arrives.

3. **Correlation Trap Proof (`Correlation vs. Causation` Table):**
   - Highlight how **Naive ML** ranks `Cooling Fan RPM (Proxy)` **#1** ($r = +0.95$).
   - Drag the **Cooling Fan RPM (Proxy)** slider in the **What-If Simulator** and click **Simulate What-If Intervention** → predicted failure drop is **0.0 pp** (no causal path to bearing failure).

4. **Pearl `do()`-Calculus Graph Surgery & Minimum-Cost Recommendation:**
   - Click **"Apply in Simulator"** on Recommendation **#1 (`Spindle Feed Rate -16.1%`)**.
   - Observe:
     - The dashed rose **`CUT do()`** edge severing `Order Batch Load → Spindle Feed Rate`.
     - Downstream cascade propagation (`Tool Torque Friction -27.6%` → `Bearing Temp -12.7%` → **Failure Risk `10.3%`**).
     - The dashed emerald **What-If Counterfactual** line dropping below the **15% Safe Target** on the telemetry chart.

5. **Multi-Domain Generality & Custom CSV Upload:**
   - Switch to **Cloud Microservices** (`Cache Eviction Rate` / `DB Connection Pool` vs `Log Buffer` proxy) and **Smart Energy Microgrid** (`BESS Discharge Cap` vs `Harmonic Distortion` proxy), or click **Upload CSV** to ingest custom telemetry.

6. **Quantitative Validation (`Benchmarks` Tab):**
   - Click **Benchmarks** in the header to display verified **97.7% Precision**, **88.6% Edge F1**, **100% Proxy Trap Avoidance**, and **0.0752 vs. 0.6176 Intervention Regret**.
