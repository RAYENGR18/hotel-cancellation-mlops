"""Tests du flow d'entraînement avec de faux modules de modélisation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from prefect.testing.utilities import prefect_test_harness

from pipelines import training_flow as tf

RESULT = {"version": "3", "threshold": 0.25, "metrics": {"roc_auc": 0.86}}


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    """Serveur Prefect temporaire : rien n'est écrit dans la vraie base."""
    with prefect_test_harness():
        yield


@pytest.fixture
def steps(monkeypatch):
    """Remplace les modules réels et note l'ordre des appels."""
    calls = []
    fakes = SimpleNamespace(
        calls=calls,
        train=lambda: RESULT,
        promote=lambda version: True,
    )

    def train_and_log():
        calls.append("train")
        return fakes.train()

    def promote_if_better(version):
        calls.append(("promote", version))
        return fakes.promote(version)

    monkeypatch.setattr(
        tf.make_dataset, "main", lambda argv: calls.append(("prepare", argv))
    )
    monkeypatch.setitem(
        sys.modules, "src.models.train", SimpleNamespace(train_and_log=train_and_log)
    )
    monkeypatch.setitem(
        sys.modules,
        "src.models.registry",
        SimpleNamespace(promote_if_better=promote_if_better),
    )
    # Pas d'attente entre deux essais pendant les tests.
    for task in (tf.prepare_data, tf.train_model, tf.promote_model):
        monkeypatch.setattr(task, "retry_delay_seconds", 0)
    return fakes


def test_steps_run_in_order(steps):
    assert tf.training_flow() == {
        "version": "3",
        "metrics": {"roc_auc": 0.86},
        "promoted": True,
    }
    assert steps.calls == [("prepare", []), "train", ("promote", "3")]


def test_worse_model_is_not_promoted(steps):
    steps.promote = lambda version: False
    assert tf.training_flow()["promoted"] is False


def test_training_is_retried_after_a_failure(steps):
    def fails_once():
        if steps.calls.count("train") == 1:
            raise ConnectionError("MLflow injoignable")
        return RESULT

    steps.train = fails_once
    assert tf.training_flow()["promoted"] is True
    assert steps.calls.count("train") == 2


def test_training_failure_stops_the_flow(steps):
    def always_fails():
        raise ConnectionError("MLflow injoignable")

    steps.train = always_fails
    with pytest.raises(ConnectionError):
        tf.training_flow()
    assert steps.calls.count("train") == 3  # 1 essai + 2 nouveaux essais
    assert ("promote", "3") not in steps.calls


@pytest.mark.parametrize("metrics", [{}, {"roc_auc": float("nan")}])
def test_invalid_metrics_block_promotion(steps, metrics):
    steps.train = lambda: {**RESULT, "metrics": metrics}
    with pytest.raises(ValueError):
        tf.training_flow()
    assert ("promote", "3") not in steps.calls


def test_deployment_points_to_the_flow():
    config = yaml.safe_load(Path("prefect.yaml").read_text(encoding="utf-8"))
    deployment = config["deployments"][0]
    path, name = deployment["entrypoint"].split(":")
    assert Path(path).exists()
    assert hasattr(tf, name)
    assert deployment["schedules"][0]["cron"] == "0 3 1 * *"
