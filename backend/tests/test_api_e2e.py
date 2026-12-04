"""End-to-end FastAPI integration tests across ingestion, causal discovery, and simulation."""

from fastapi.testclient import TestClient

from causaltwin.api import app

client = TestClient(app)


def test_health_and_preset_listing() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    presets = client.get("/api/v1/datasets/presets")
    assert presets.status_code == 200
    ids = {p["dataset_id"] for p in presets.json()}
    assert {"smart_manufacturing", "cloud_microservices", "energy_microgrid"}.issubset(ids)


def test_full_manufacturing_causal_workflow_via_api() -> None:
    detail = client.get("/api/v1/datasets/smart_manufacturing?limit=80")
    assert detail.status_code == 200
    assert len(detail.json()["rows"]) == 80

    graph_resp = client.get("/api/v1/causal/graph/smart_manufacturing")
    assert graph_resp.status_code == 200
    graph = graph_resp.json()
    assert graph["drift_detected"] is True
    roles = {n["name"]: n["role"] for n in graph["nodes"]}
    assert roles["spindle_feed_rate"] == "root_cause"
    assert roles["cooling_fan_rpm"] == "spurious_proxy"

    ident = client.get("/api/v1/causal/identifiability/smart_manufacturing/spindle_feed_rate")
    assert ident.status_code == 200
    assert ident.json()["identifiable"] is True

    sim_root = client.post(
        "/api/v1/simulate/intervene",
        json={
            "dataset_id": "smart_manufacturing",
            "interventions": [{"variable": "spindle_feed_rate", "delta_pct": -15.0}],
            "horizon_steps": 25,
        },
    )
    assert sim_root.status_code == 200
    assert sim_root.json()["failure_reduction_abs"] > 0.50

    sim_proxy = client.post(
        "/api/v1/simulate/counterfactual",
        json={
            "dataset_id": "smart_manufacturing",
            "interventions": [{"variable": "cooling_fan_rpm", "delta_pct": -20.0}],
            "horizon_steps": 20,
        },
    )
    assert sim_proxy.status_code == 200
    assert abs(sim_proxy.json()["failure_reduction_abs"]) < 0.02

    rec_resp = client.get("/api/v1/recommend/interventions/smart_manufacturing")
    assert rec_resp.status_code == 200
    rec = rec_resp.json()
    assert rec["recommendations"][0]["predicted_failure_prob"] <= 0.16
    comp = {c["variable"]: c for c in rec["correlation_vs_causal"]}
    assert comp["cooling_fan_rpm"]["naive_rank"] == 1
    assert comp["cooling_fan_rpm"]["is_spurious_proxy"] is True


def test_custom_csv_upload_and_streaming_endpoints() -> None:
    csv_lines = ["timestamp,driver_a,proxy_b,failure_prob"]
    for i in range(45):
        driver = 10.0 + 0.8 * i
        proxy = 50.0 + 2.5 * i
        fail = min(0.95, max(0.05, 0.02 * i))
        csv_lines.append(f"2026-12-03T00:{i:02d}:00Z,{driver:.2f},{proxy:.2f},{fail:.4f}")

    upload = client.post(
        "/api/v1/datasets/upload-csv",
        files={"file": ("custom.csv", "\n".join(csv_lines), "text/csv")},
        data={
            "dataset_id": "custom_e2e",
            "target_node": "failure_prob",
            "controllable_cols": "driver_a",
            "title": "Custom E2E Test",
        },
    )
    assert upload.status_code == 200
    assert upload.json()["num_rows"] == 45

    timeline = client.get("/api/v1/causal/timeline/smart_manufacturing?window_size=160")
    assert timeline.status_code == 200
    assert len(timeline.json()) >= 3

    snap = client.get("/api/v1/stream/snapshot/smart_manufacturing?step=-1")
    assert snap.status_code == 200
    assert snap.json()["alert"] is True

    frames = []
    with client.websocket_connect(
        "/api/v1/stream/telemetry/smart_manufacturing?start_step=390&interval_ms=0&max_frames=3"
    ) as ws:
        for _ in range(3):
            frames.append(ws.receive_json())
    assert [f["step"] for f in frames] == [390, 391, 392]
    assert all(f["alert"] is True for f in frames)
