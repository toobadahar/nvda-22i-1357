import json

from fastapi.testclient import TestClient

from src.api import create_app, latest_prediction_path
from src.config import load_settings
from src.registry import Registry
from src.serving import ServingState

TOKEN = "super-secret-token"
REQUIRED_METRICS = [
    'nvda_predictions_total{status="PREDICTED"}',
    'nvda_predictions_total{status="ABSTAINED"}',
    "nvda_data_validation_failures_total",
    "nvda_drift_detected",
    'nvda_model_retrains_total{outcome="promoted"}',
    'nvda_model_retrains_total{outcome="rejected"}',
    'nvda_model_retrains_total{outcome="failed"}',
    "nvda_prediction_latency_seconds_bucket",
    "nvda_submission_failures_total",
]


def make_client(tmp_path, with_model=True):
    settings = load_settings({"ROLL_NO": "0123", "DATA_MODE": "replay",
                              "MARKET_API_URL": "https://x.test", "MARKET_API_TOKEN": TOKEN,
                              "SESSION_ID": "s1", "EVIDENCE_PATH": str(tmp_path / "ev")})
    models = tmp_path / "models"
    if with_model:
        reg = Registry(models)
        m = reg.register(reg.next_version(), {"w": 1},
                         {"trained_through": "2018-02-07", "validation_metrics": {}})
        reg.promote(m["model_version"], "test")
    state = ServingState(str(models), settings.roll_no)
    return TestClient(create_app(settings, state)), settings


def test_health_and_ready(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/health").json() == {"status": "ok", "roll_no": "0123"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json() == {"ready": True, "model_version": "nvda-v1"}


def test_ready_503_without_model(tmp_path):
    client, _ = make_client(tmp_path, with_model=False)
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["ready"] is False


def test_prediction_latest_404_then_envelope(tmp_path):
    client, settings = make_client(tmp_path)
    assert client.get("/prediction/latest").status_code == 404
    path = latest_prediction_path(settings.evidence_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"event_id": "evt-1", "status": "PREDICTED"}))
    assert client.get("/prediction/latest").json()["event_id"] == "evt-1"


def test_metrics_exposes_required_names(tmp_path):
    client, _ = make_client(tmp_path)
    text = client.get("/metrics").text
    for name in REQUIRED_METRICS:
        assert name in text, name
    assert 'nvda_model_info{model_version="nvda-v1"} 1.0' in text


def test_agent_status_shape(tmp_path):
    client, _ = make_client(tmp_path)
    body = client.get("/agent/status").json()
    assert set(body) == {"roll_no", "last_event_id", "state", "last_action", "model_version",
                         "drift_detected", "last_receipt_id"}


def test_no_secret_in_any_response(tmp_path):
    client, _ = make_client(tmp_path)
    for path in ("/health", "/ready", "/prediction/latest", "/metrics", "/agent/status"):
        assert TOKEN not in client.get(path).text
