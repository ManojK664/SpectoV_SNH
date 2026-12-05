"""Accuracy, DAG acyclicity, drift, and proxy-separation tests for causal discovery."""

import networkx as nx
import pytest

from causaltwin.causal import (
    CorrelationalBaseline,
    discover_causal_graph,
    discover_dynamic_causal_timeline,
)
from causaltwin.data import simulate_scenario
from causaltwin.schemas import NodeRole


@pytest.mark.parametrize(
    ("dataset_id", "expected_root", "expected_proxy"),
    [
        ("smart_manufacturing", "spindle_feed_rate", "cooling_fan_rpm"),
        ("cloud_microservices", "cache_eviction_rate", "log_buffer_pct"),
        ("energy_microgrid", "battery_discharge_cap_pct", "harmonic_distortion_thd"),
    ],
)
def test_discovery_separates_root_cause_from_spurious_proxy(
    dataset_id: str,
    expected_root: str,
    expected_proxy: str,
) -> None:
    ds = simulate_scenario(dataset_id, n_steps=400, seed=42)
    graph = discover_causal_graph(ds)

    nx_graph = nx.DiGraph([(e.source, e.target) for e in graph.edges])
    assert nx.is_directed_acyclic_graph(nx_graph)
    assert all(e.source != ds.target_node for e in graph.edges)
    assert all(e.source != expected_proxy for e in graph.edges)

    node_map = {n.name: n for n in graph.nodes}
    assert node_map[expected_root].role == NodeRole.ROOT_CAUSE
    assert node_map[expected_proxy].role == NodeRole.SPURIOUS_PROXY
    assert abs(node_map[expected_root].causal_effect_on_target) >= 0.05
    assert abs(node_map[expected_proxy].causal_effect_on_target) < 0.05
    assert abs(node_map[expected_root].causal_effect_on_target) > abs(
        node_map[expected_proxy].causal_effect_on_target
    )

    baseline = CorrelationalBaseline().fit(ds)
    comparison = {c.variable: c for c in baseline.compare_with_causal(graph)}
    assert comparison[expected_proxy].naive_rank == 1
    assert comparison[expected_proxy].is_spurious_proxy is True
    assert comparison[expected_root].is_spurious_proxy is False
    assert comparison[expected_root].causal_rank <= 2
    assert comparison[expected_root].causal_rank < comparison[expected_proxy].causal_rank


@pytest.mark.parametrize(
    ("dataset_id", "core_edges"),
    [
        (
            "smart_manufacturing",
            {
                ("spindle_feed_rate", "tool_friction"),
                ("tool_friction", "bearing_temp"),
                ("bearing_temp", "bearing_failure_prob"),
            },
        ),
        (
            "cloud_microservices",
            {
                ("cache_eviction_rate", "db_lock_wait_ms"),
                ("db_lock_wait_ms", "retry_amplification"),
                ("api_p99_latency_ms", "service_outage_prob"),
            },
        ),
        (
            "energy_microgrid",
            {
                ("battery_discharge_cap_pct", "bus_voltage_deviation"),
                ("bus_voltage_deviation", "transformer_thermal_load"),
                ("transformer_thermal_load", "grid_trip_prob"),
            },
        ),
    ],
)
def test_discovery_recovers_core_ground_truth_pathways(
    dataset_id: str,
    core_edges: set[tuple[str, str]],
) -> None:
    ds = simulate_scenario(dataset_id, n_steps=400, seed=42)
    graph = discover_causal_graph(ds)
    discovered_pairs = {(e.source, e.target) for e in graph.edges}

    assert core_edges.issubset(discovered_pairs)
    gt_pairs = {(e["source"], e["target"]) for e in (ds.ground_truth_edges or [])}
    recall = len(discovered_pairs & gt_pairs) / max(len(gt_pairs), 1)
    assert recall >= 0.65


def test_sliding_window_timeline_detects_regime_drift() -> None:
    ds = simulate_scenario("smart_manufacturing", n_steps=400, seed=42)
    timeline = discover_dynamic_causal_timeline(ds, window_size=160, step_size=80)

    assert len(timeline) >= 3
    assert timeline[0].drift_detected is False
    assert any(w.drift_detected and w.drift_score >= 0.30 for w in timeline[1:])
