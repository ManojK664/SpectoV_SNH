# Hackathon Submission Checklist — SpectoV `SNH-AI-01` (CausalTwin)

- [x] **Heterogeneous Time-Series & Event Ingestion:** Timestamp resampling, missing-value interpolation, event impulse encoding, and custom CSV/JSON upload validated (`test_data_engine.py`, `test_api_e2e.py`).
- [x] **Dynamic Causal Graph Discovery:** Lagged Granger-Ridge + innovation residuals + Fisher-$z$ PC conditional independence pruning + DAG acyclicity + sliding-window drift detection (`88.6%` Edge F1, `97.7%` Precision, `SHD = 2.0`).
- [x] **Correlation vs. Intervention Causation Separation:** `CorrelationalBaseline` vs. CausalTwin `do()`-effect proves `100%` spurious proxy trap avoidance across all 4 domain benchmarks.
- [x] **What-If Simulator & Downstream Cascade:** Pearl `do(X = x)` graph surgery + 3-step counterfactual replay (`Abduction → Action → Prediction`) verified against ground-truth SCM oracles (`test_scm.py`).
- [x] **Minimum-Cost Intervention Recommender:** Constrained Pareto optimizer respecting controllability, safe bounds, and normalized cost (`test_optimizer.py`, `test_scenarios_smoke.py`).
- [x] **Confidence & Explanation Layer:** Vectorized residual bootstrap 95% CI, Pearl Backdoor Criterion identifiability audit, and natural-language causal narrative.
- [x] **CI/CD & Repository Hygiene:** GitHub Actions backend (`ruff` + `pytest`) and frontend (`tsc` + `vite build`) checks passing; zero build artifacts or secrets committed; MIT licensed; `v1.0.0` tagged.
