"""Tests de l'entraînement, du choix du seuil et de la promotion."""

import json

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.api.model import get_model_version, load_model
from src.api.schemas import Booking
from src.features.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET
from src.models import registry, train
from src.models.evaluate import choose_threshold, compute_metrics


def fake_bookings(year: int, months: list[str], n: int = 200) -> pd.DataFrame:
    """Réservations fictives : plus le délai est long, plus on annule."""
    rng = np.random.default_rng(year)
    df = pd.DataFrame({c: rng.integers(0, 3, n) for c in NUMERIC})
    df["lead_time"] = rng.integers(0, 300, n)
    for column in CATEGORICAL:
        df[column] = rng.choice(["A", "B"], n)
    df["arrival_date_year"] = year
    df["arrival_date_month"] = rng.choice(months, n)
    df[TARGET] = (df["lead_time"] + rng.normal(0, 40, n) > 150).astype(int)
    return df


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    """Données fictives et MLflow temporaire, sans toucher au vrai projet."""
    pd.concat(
        [fake_bookings(2016, ["March"]), fake_bookings(2016, ["October"])]
    ).to_csv(tmp_path / "train.csv", index=False)
    fake_bookings(2017, ["March"]).to_csv(tmp_path / "test.csv", index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setattr(train, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(train, "TEST_PATH", tmp_path / "test.csv")
    monkeypatch.setattr(registry, "TEST_PATH", tmp_path / "test.csv")
    monkeypatch.setattr(train, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(
        train,
        "candidates",
        lambda: {"dummy": DummyClassifier(), "logreg": LogisticRegression()},
    )
    yield tmp_path
    mlflow.set_tracking_uri(None)


def test_features_match_the_api():
    assert set(FEATURES) == set(Booking.model_fields)
    assert len(FEATURES) == len(set(FEATURES))


def test_validation_is_the_end_of_2016():
    df = pd.DataFrame(
        {
            "arrival_date_year": [2015, 2016, 2016],
            "arrival_date_month": ["October", "March", "October"],
        }
    )
    fit, valid = train.split_validation(df)
    assert list(fit.index) == [0, 1]
    assert list(valid.index) == [2]


def test_threshold_reaches_the_target_recall():
    y = [0, 0, 1, 0, 1, 1, 1, 1]
    probas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    threshold = choose_threshold(y, probas, target_recall=0.8)
    assert threshold == 0.5
    assert compute_metrics(y, probas, threshold)["recall"] == 0.8


def test_all_real_candidates_can_be_trained():
    df = fake_bookings(2016, ["March"])
    for estimator in train.candidates().values():
        model = train.build_pipeline(estimator).fit(df[FEATURES], df[TARGET])
        assert model.predict_proba(df[FEATURES]).shape == (len(df), 2)


def test_train_promote_and_serve(workspace, monkeypatch):
    result = train.train_and_log()
    assert set(result) == {"version", "threshold", "metrics"}
    assert result["metrics"]["roc_auc"] > 0.8  # logreg choisi, pas dummy

    reports = workspace / "reports"
    assert json.loads((reports / "metrics.json").read_text())["algorithm"] == "logreg"
    assert (reports / "confusion_matrix.png").exists()
    assert (reports / "roc_curve.png").exists()

    assert registry.latest_version() == result["version"]
    assert registry.promote_if_better(result["version"]) is True

    # L'API de Chedi retrouve ce modèle et son seuil.
    monkeypatch.setenv("MODEL_URI", "models:/hotel-cancellation@production")
    model = load_model()
    bookings = fake_bookings(2017, ["March"], n=5)[FEATURES]
    assert model.predict_proba(bookings).shape == (5, 2)
    assert float(get_model_version().tags["threshold"]) == result["threshold"]


def test_only_a_better_model_is_promoted(workspace, monkeypatch):
    first = train.train_and_log()["version"]
    registry.promote_if_better(first)
    assert registry.promote_if_better(first) is True  # relance sans effet

    monkeypatch.setattr(train, "candidates", lambda: {"dummy": DummyClassifier()})
    worse = train.train_and_log()["version"]
    assert registry.promote_if_better(worse) is False
    assert registry.current_version(mlflow.MlflowClient()) == first


def test_better_model_replaces_the_current_one(workspace, monkeypatch):
    good = train.candidates
    monkeypatch.setattr(train, "candidates", lambda: {"dummy": DummyClassifier()})
    registry.promote_if_better(train.train_and_log()["version"])

    monkeypatch.setattr(train, "candidates", good)
    better = train.train_and_log()["version"]
    assert registry.promote_if_better(better) is True
    assert registry.current_version(mlflow.MlflowClient()) == better


def test_latest_version_without_model(workspace):
    with pytest.raises(SystemExit):
        registry.latest_version()
