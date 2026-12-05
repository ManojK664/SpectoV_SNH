"""Full scenario smoke tests verifying every domain preset end-to-end via API."""

import pytest
from fastapi.testclient import TestClient

from causaltwin.api import app

client = TestClient(app)


@pytest.mark.parametrize(
    ("dataset_id", "expected_root", "expected_proxy"),
    [
        ("smart_manufacturing", "spindle_feed_rate", "cooling_fan_rpm"),
        ("cloud_microservices", "cache_eviction_rate", "log_buffer_pct"),
        ("energy_microgrid", "battery_discharge_cap_pct", "harmonic_distortion_thd"),
    ],
)
def test_preset_end_to_end_reduces_failure_below_target_threshold(
    dataset_id: str,
    expected_root: str,
    expected_proxy: str,
) -> None:
    detail = client.get(f"/api/v1/datasets/{dataset_id}?limit=120")
    assert detail.status_code == 200
    assert len(detail.json()["rows"]) == 120

    graph = client.get(f"/api/v1/causal/graph/{dataset_id}").json()
    roles = {n["name"]: n["role"] for n in graph["nodes"]}
    assert roles[expected_root] == "root_cause"
    assert roles[expected_proxy] == "spurious_proxy"

    rec = client.get(f"/api/v1/recommend/interventions/{dataset_id}?target_threshold=0.15").json()
    assert len(rec["recommendations"]) >= 1
    top = rec["recommendations"][0]
    assert top["predicted_failure_prob"] <= 0.15
    assert top["failure_reduction_abs"] > 0.50

    # Applying top recommendation via /simulate/intervene reproduces safe target risk
    sim = client.post(
        "/api/v1/simulate/intervene",
        json={
            "dataset_id": dataset_id,
            "interventions": top["interventions"],
            "horizon_steps": 25,
        },
    ).json()
    assert sim["intervened_failure_prob"] <= 0.15
    assert sim["identifiable"] is True


def test_benchmark_summary_endpoint_returns_verified_metrics() -> None:
    resp = client.get("/api/v1/benchmark/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["proxy_trap_avoided_rate"] == 1.0
    assert body["summary"]["mean_edge_f1"] >= 0.80
    assert len(body["scenarios"]) >= 3
