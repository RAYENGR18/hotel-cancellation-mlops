"""Tests des métriques Prometheus et du seuil de décision."""

import json
from types import SimpleNamespace

import mlflow
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.api import main as api_main
from src.api.main import app
from src.api.model import get_model_version, resolve_threshold
from tests.test_api import BOOKING, FakeModel


def value(name, **labels):
    """Valeur actuelle d'une métrique (0 si elle n'existe pas encore)."""
    return REGISTRY.get_sample_value(name, labels) or 0


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DRIFT_REPORT", str(tmp_path / "drift.json"))
    app.state.model = FakeModel()
    app.state.threshold = 0.5
    yield TestClient(app)
    app.state.model = None


def test_metrics_endpoint_format(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "hotel_predictions_total" in r.text


def test_requests_and_latency_are_counted(client):
    labels = {"method": "POST", "path": "/predict"}
    ok = value("hotel_http_requests_total", status="200", **labels)
    bad = value("hotel_http_requests_total", status="422", **labels)
    timed = value("hotel_http_request_duration_seconds_count", **labels)

    client.post("/predict", json=BOOKING)
    client.post("/predict", json={**BOOKING, "lead_time": -3})

    assert value("hotel_http_requests_total", status="200", **labels) == ok + 1
    assert value("hotel_http_requests_total", status="422", **labels) == bad + 1
    assert value("hotel_http_request_duration_seconds_count", **labels) == timed + 2


def test_unexpected_error_is_counted_as_500(client):
    class BrokenModel:
        def predict_proba(self, df):
            raise RuntimeError("panne")

    app.state.model = BrokenModel()
    labels = {"method": "POST", "path": "/predict", "status": "500"}
    before = value("hotel_http_requests_total", **labels)
    r = TestClient(app, raise_server_exceptions=False).post("/predict", json=BOOKING)
    assert r.status_code == 500
    assert value("hotel_http_requests_total", **labels) == before + 1


def test_unknown_url_does_not_create_a_series(client):
    client.get("/page-inexistante")
    text = client.get("/metrics").text
    assert "page-inexistante" not in text
    assert 'path="inconnu"' in text


def test_predictions_are_counted_by_result(client):
    canceled = value("hotel_predictions_total", result="canceled")
    kept = value("hotel_predictions_total", result="kept")
    risky = {**BOOKING, "deposit_type": "Non Refund"}
    client.post("/predict/batch", json={"bookings": [BOOKING, BOOKING, risky]})
    assert value("hotel_predictions_total", result="canceled") == canceled + 1
    assert value("hotel_predictions_total", result="kept") == kept + 2


def test_drift_report_is_exposed_and_reread(client, tmp_path):
    report = tmp_path / "drift.json"
    report.write_text(
        json.dumps({"drift_share": 0.41, "alert": True, "features": {"adr": 0.82}})
    )
    text = client.get("/metrics").text
    assert "hotel_drift_share 0.41" in text
    assert 'hotel_drift_psi{feature="adr"} 0.82' in text

    report.write_text(json.dumps({"drift_share": 0.1, "features": {}}))
    assert "hotel_drift_share 0.1" in client.get("/metrics").text


@pytest.mark.parametrize("content", [None, "{pas du json", "[]", '{"features": {}}'])
def test_missing_or_invalid_drift_report(client, tmp_path, content):
    if content is not None:
        (tmp_path / "drift.json").write_text(content)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "hotel_drift_share" not in r.text


@pytest.mark.parametrize(
    "env, tags, expected",
    [
        (None, {}, 0.5),
        (None, {"threshold": "0.25"}, 0.25),
        ("0.4", {"threshold": "0.25"}, 0.4),
        ("", {"threshold": "0.25"}, 0.25),
        ("abc", {"threshold": "0.25"}, 0.25),
        (None, {"threshold": "7"}, 0.5),
    ],
)
def test_threshold_priority(monkeypatch, env, tags, expected):
    if env is None:
        monkeypatch.delenv("THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("THRESHOLD", env)
    assert resolve_threshold(tags) == expected


def test_startup_uses_model_threshold(monkeypatch):
    monkeypatch.delenv("THRESHOLD", raising=False)
    version = SimpleNamespace(version="3", tags={"threshold": "0.15"})
    monkeypatch.setattr(api_main, "load_model", FakeModel)
    monkeypatch.setattr(api_main, "get_model_version", lambda: version)
    with TestClient(app) as client:
        # FakeModel renvoie 0,2 : c'est au-dessus de 0,15, mais pas de 0,5.
        assert client.post("/predict", json=BOOKING).json()["will_cancel"] is True
        assert 'hotel_model_info{version="3"} 1.0' in client.get("/metrics").text
    app.state.model = None
    app.state.threshold = 0.5


@pytest.mark.parametrize(
    "uri, expected",
    [
        ("models:/hotel-cancellation@production", ("alias", "production")),
        ("models:/hotel-cancellation/4", ("version", "4")),
        ("runs:/abc/model", None),
        ("", None),
    ],
)
def test_get_model_version(monkeypatch, uri, expected):
    class FakeClient:
        def get_model_version_by_alias(self, name, alias):
            assert name == "hotel-cancellation"
            return ("alias", alias)

        def get_model_version(self, name, version):
            assert name == "hotel-cancellation"
            return ("version", version)

    monkeypatch.setattr(mlflow, "MlflowClient", FakeClient)
    monkeypatch.setenv("MODEL_URI", uri)
    assert get_model_version() == expected
