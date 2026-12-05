"""Reproducible quantitative benchmark comparing CausalTwin against Correlational ML."""

import json
import time
from pathlib import Path

from causaltwin.causal import (
    CorrelationalBaseline,
    InterventionOptimizer,
    StructuralCausalModel,
    discover_causal_graph,
)
from causaltwin.data import simulate_scenario
from causaltwin.schemas import InterventionSpec

SCENARIO_IDS = [
    "canonical_scm",
    "smart_manufacturing",
    "cloud_microservices",
    "energy_microgrid",
]


def evaluate_scenario(dataset_id: str) -> dict[str, object]:
    """Compute structural discovery metrics and intervention regret on one domain."""
    t0 = time.perf_counter()
    dataset = simulate_scenario(dataset_id, n_steps=400, seed=42)
    graph = discover_causal_graph(dataset, compare_baseline=True)
    scm = StructuralCausalModel().fit(dataset, graph)
    rec = InterventionOptimizer(dataset, scm, graph, target_threshold=0.15).recommend(top_k=4)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    discovered_edges = {(e.source, e.target) for e in graph.edges}
    gt_edges = {(e["source"], e["target"]) for e in (dataset.ground_truth_edges or [])}

    tp = len(discovered_edges & gt_edges)
    fp = len(discovered_edges - gt_edges)
    fn = len(gt_edges - discovered_edges)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    shd = fp + fn

    # Evaluate naive ML #1 recommendation vs CausalTwin #1 recommendation against true oracle
    baseline_ml = CorrelationalBaseline().fit(dataset)
    naive_top = baseline_ml.get_controllable_rankings()[0]
    naive_var = next(v for v in dataset.variables if v.name == naive_top.variable)
    naive_cur = dataset.rows[-1].values[naive_var.name]
    naive_target_val = (
        naive_var.min_bound
        if naive_top.pearson_corr > 0 and naive_var.min_bound is not None
        else (naive_var.max_bound if naive_var.max_bound is not None else naive_cur * 0.85)
    )

    oracle_base = simulate_scenario(dataset_id, n_steps=400, seed=42).rows[-1].failure_prob or 0.0
    oracle_naive_ds = simulate_scenario(
        dataset_id,
        n_steps=400,
        seed=42,
        interventions={naive_var.name: float(naive_target_val)},
        intervene_from_step=300,
    )
    oracle_naive_prob = oracle_naive_ds.rows[-1].failure_prob or 0.0
    naive_oracle_reduction = max(0.0, oracle_base - oracle_naive_prob)

    top_causal = rec.recommendations[0]
    causal_do_map = {
        s.variable: float(s.target_value)
        for s in top_causal.interventions
        if s.target_value is not None
    }
    oracle_causal_ds = simulate_scenario(
        dataset_id,
        n_steps=400,
        seed=42,
        interventions=causal_do_map,
        intervene_from_step=300,
    )
    oracle_causal_prob = oracle_causal_ds.rows[-1].failure_prob or 0.0
    causal_oracle_reduction = max(0.0, oracle_base - oracle_causal_prob)

    # Intervention regret relative to achieving target <= 0.15
    target_prob = 0.15
    naive_regret = max(0.0, oracle_naive_prob - target_prob)
    causal_regret = max(0.0, oracle_causal_prob - target_prob)

    # Also record predicted vs oracle alignment
    specs = [
        InterventionSpec(variable=s.variable, target_value=s.target_value)
        for s in top_causal.interventions
    ]
    sim_pred = scm.intervene(specs, horizon_steps=25)

    return {
        "dataset_id": dataset_id,
        "title": dataset.title,
        "domain": dataset.domain.value,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "edge_f1": round(f1, 4),
        "shd": shd,
        "naive_top_pick": naive_var.name,
        "naive_fell_into_proxy_trap": any(
            c.variable == naive_var.name and c.is_spurious_proxy for c in rec.correlation_vs_causal
        ),
        "naive_oracle_reduction_pp": round(naive_oracle_reduction * 100.0, 2),
        "causal_top_action": top_causal.readable_action,
        "causal_oracle_reduction_pp": round(causal_oracle_reduction * 100.0, 2),
        "causal_predicted_prob": round(sim_pred.intervened_failure_prob, 4),
        "oracle_after_causal_prob": round(oracle_causal_prob, 4),
        "naive_regret": round(naive_regret, 4),
        "causal_regret": round(causal_regret, 4),
        "runtime_ms": elapsed_ms,
    }


def run_all_benchmarks() -> dict[str, object]:
    """Run benchmarks across all registered scenarios and aggregate summary statistics."""
    scenarios = [evaluate_scenario(ds_id) for ds_id in SCENARIO_IDS]
    n = len(scenarios)
    summary = {
        "mean_precision": round(sum(float(s["precision"]) for s in scenarios) / n, 4),
        "mean_recall": round(sum(float(s["recall"]) for s in scenarios) / n, 4),
        "mean_edge_f1": round(sum(float(s["edge_f1"]) for s in scenarios) / n, 4),
        "mean_shd": round(sum(int(s["shd"]) for s in scenarios) / n, 2),
        "proxy_trap_avoided_rate": round(
            sum(1 for s in scenarios if s["naive_fell_into_proxy_trap"]) / n, 4
        ),
        "mean_causal_reduction_pp": round(
            sum(float(s["causal_oracle_reduction_pp"]) for s in scenarios) / n, 2
        ),
        "mean_naive_reduction_pp": round(
            sum(float(s["naive_oracle_reduction_pp"]) for s in scenarios) / n, 2
        ),
        "mean_causal_regret": round(sum(float(s["causal_regret"]) for s in scenarios) / n, 4),
        "mean_naive_regret": round(sum(float(s["naive_regret"]) for s in scenarios) / n, 4),
    }
    return {"summary": summary, "scenarios": scenarios}


if __name__ == "__main__":
    report = run_all_benchmarks()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
