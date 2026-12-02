# Mathematical Formulation — CausalTwin Engine

CausalTwin models dynamic industrial, cloud, and energy systems as a **Dynamic Structural Causal Model (SCM)** over a directed acyclic graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ rather than a static associational predictor $P(Y \mid X)$.

---

## 1. Four-Stage Causal Discovery Pipeline

Given standardized telemetry $\{X_1(t), \dots, X_p(t)\}_{t=1}^T$ and target failure probability $Y(t) \in [0, 1]$:

1. **Time-Lagged Granger-Ridge Estimation (`estimate_lagged_granger_edges`):**
   For each candidate target $X_j$ and lag window $\tau \in \{1, \dots, L\}$, fit full vs. leave-one-source-out Ridge regressions:
   $$X_j(t) = \sum_{i=1}^p \sum_{\tau=1}^L w_{i,\tau \to j} X_i(t - \tau) + \varepsilon_j(t)$$
   Retain lagged links $X_i(t - \tau^*) \to X_j(t)$ where the partial F-test satisfies $p \le \alpha$ and $|w_{i,\tau^* \to j}| \ge w_{\min}$.

2. **Innovation Residual Extraction (`_compute_innovation_residuals`):**
   To prevent non-stationary trends or regime shifts from inducing spurious contemporaneous correlations, extract one-step innovation residuals:
   $$e_j(t) = X_j(t) - \hat{X}_j(t \mid \text{PA}_{\text{lag}}(X_j))$$

3. **PC-Style Conditional Independence Pruning (`prune_and_discover_contemporaneous_edges`):**
   Test conditional independence $e_i \perp e_j \mid e_Z$ across conditioning sets $|Z| \in \{0, 1, 2, 3\}$ using Fisher's $z$-transform on partial correlation $r_{ij \cdot Z}$:
   $$z = \frac{1}{2}\ln\left(\frac{1 + r_{ij \cdot Z}}{1 - r_{ij \cdot Z}}\right)\sqrt{N - |Z| - 3}$$
   Any edge that vanishes when conditioning on a shared confounder or mediator (such as `cooling_fan_rpm` given `order_batch_load` and `bearing_temp`) is pruned.

4. **DAG Acyclicity & Role Classification (`enforce_dag_acyclicity`, `classify_node_roles_and_effects`):**
   Deduplicate parallel links, break any weak feedback loops to enforce a strict DAG, compute total directed path effect $\sum_{\pi: v \leadsto Y} \prod_{(a,b) \in \pi} w_{a \to b}$, and tag each node as `root_cause`, `mediator`, `confounder`, `spurious_proxy`, or `target`.

---

## 2. Structural Equations & Logit Failure Head

Along topological order $\pi$ of $\mathcal{G}$, each node is modeled as:

$$X_i(t) = \beta_{i,0} + \sum_{(u, \tau) \in \text{PA}_i} \beta_{u,\tau \to i} X_u(t - \tau) + U_i(t)$$

For the bounded failure probability target $Y(t) \in (0, 1)$, structural equations are fitted in logit space so predictions respect probability saturation:

$$\text{logit}(Y(t)) = \ln\left(\frac{Y(t)}{1 - Y(t)}\right) = \beta_{Y,0} + \sum_{(u, \tau) \in \text{PA}_Y} \beta_{u,\tau \to Y} X_u(t - \tau) + U_Y(t)$$

---

## 3. Pearl `do()`-Calculus Graph Surgery

Conventional ML predicts $P(Y \mid X = x)$, which leaks confounded correlations. CausalTwin computes $P(Y \mid do(X = x))$ by **severing all incoming causal edges** into the intervened variable(s) $\mathcal{I}$:

```mermaid
flowchart LR
    C[Confounder: Order Batch Load] --> R[Root Cause: Spindle Feed Rate]
    C --> P[Spurious Proxy: Cooling Fan RPM]
    R -->|lag 1| M[Mediator: Tool Friction & Temp]
    M --> Y[Target: Bearing Failure Risk]
    M --> P
    style P stroke-dasharray: 5 5
```

Under $do(\text{Spindle Feed Rate} = x^*)$:
- The edge $\text{Confounder} \to \text{Spindle Feed Rate}$ is **cut** ($PA_{\text{feed}} \leftarrow \emptyset$).
- $\text{Spindle Feed Rate}$ is clamped to $x^*$ across the simulation horizon, propagating downstream through $\text{Tool Friction} \to \text{Bearing Temp} \to \text{Bearing Failure Risk}$.
- Conversely, under $do(\text{Cooling Fan RPM} = x^*)$, no directed path reaches $\text{Bearing Failure Risk}$, yielding $\Delta P(\text{Failure}) \approx 0$.

---

## 4. Three-Step Counterfactual Replay (Rung 3)

Given an observed failure trajectory $\{X(t)\}_{t=t_0}^{t_1}$:

1. **Abduction:** Recover the historical exogenous noise sequence $\hat{U}_i(t) = X_i(t) - \hat{f}_i(\text{PA}_i(t))$ across $[t_0, t_1]$.
2. **Action:** Replace structural equations for $v \in \mathcal{I}$ with $X_v(t) \leftarrow x_v^*$.
3. **Prediction:** Replay the structural equations forward from $t_0$ to $t_1$ using the abducted noises $\hat{U}_i(t)$ to answer: *"Had we intervened at $t_0$, what would the failure risk have been at $t_1$?"*

---

## 5. Sliding-Window Drift Scoring

Between consecutive causal windows $\mathcal{G}_{t-1}$ and $\mathcal{G}_t$:

$$D(\mathcal{G}_{t-1}, \mathcal{G}_t) = 0.45 \cdot d_{\text{Jaccard}}(E_{t-1}, E_t) + 0.35 \cdot \min(1.5\,\overline{|\Delta w|},\, 1) + 0.20 \cdot \min(2\,|\Delta \bar{Y}|,\, 1)$$

A structural regime drift alert triggers whenever $D \ge 0.22$.
