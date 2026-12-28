"""Tests du flow de surveillance, sans MLflow ni entraînement réel."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from prefect.testing.utilities import prefect_test_harness

from pipelines import monitoring_flow as mf


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    """Serveur Prefect temporaire : rien n'est écrit dans la vraie base."""
    with prefect_test_harness():
        yield


@pytest.fixture
def fakes(monkeypatch):
    """Remplace les données, la dérive et le modèle, et note les appels."""
    reference = pd.DataFrame({"arrival_date_month": ["May"], "row": [0]})
    production = pd.DataFrame(
        {"arrival_date_month": ["January", "February", "March"], "row": [1, 2, 3]}
    )
    calls = {"alert": True, "promoted": True}

    def compute_drift(old, new):
        calls["checked"] = new["row"].tolist()
        return {"drift_share": 0.4, "alert": calls["alert"], "drifted": ["adr"]}

    def train_and_log(known, current):
        calls["known"] = known["row"].tolist()
        calls["test"] = current["row"].tolist()
        return {"version": "7"}

    def promote_if_better(version, current):
        calls["compared"] = (version, current["row"].tolist())
        return calls["promoted"]

    monkeypatch.setattr(
        mf.train,
        "load_data",
        lambda path: reference if path == mf.train.TRAIN_PATH else production,
    )
    monkeypatch.setattr(mf, "compute_drift", compute_drift)
    monkeypatch.setattr(mf, "save_json", lambda report: None)
    monkeypatch.setattr(mf, "save_html", lambda old, new: None)
    monkeypatch.setattr(mf.train, "train_and_log", train_and_log)
    monkeypatch.setattr(mf.registry, "promote_if_better", promote_if_better)
    return calls


def test_no_alert_means_no_training(fakes):
    fakes["alert"] = False
    result = mf.monitoring_flow(2)
    assert result["alert"] is False
    assert result["promoted"] is False
    assert "known" not in fakes


def test_alert_retrains_on_previous_months_only(fakes):
    result = mf.monitoring_flow(2)
    assert result["version"] == "7"
    assert result["promoted"] is True
    assert fakes["known"] == [0, 1]  # référence et janvier, jamais février
    assert fakes["test"] == [2]
    assert fakes["compared"] == ("7", [2])


def test_worse_model_is_not_promoted(fakes):
    fakes["promoted"] = False
    assert mf.monitoring_flow(2)["promoted"] is False


def test_last_month_by_default(fakes):
    assert mf.monitoring_flow()["month"] == 3
    assert fakes["checked"] == [3]


def test_unknown_month_is_refused(fakes):
    with pytest.raises(ValueError):
        mf.monitoring_flow(12)


def test_deployment_points_to_the_flow():
    config = yaml.safe_load(Path("prefect.yaml").read_text(encoding="utf-8"))
    deployment = {d["name"]: d for d in config["deployments"]}["surveillance-mensuelle"]
    path, name = deployment["entrypoint"].split(":")
    assert Path(path).exists()
    assert hasattr(mf, name)
