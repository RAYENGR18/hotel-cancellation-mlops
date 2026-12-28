"""Tests de la détection de dérive et du simulateur."""

import json

import numpy as np
import pandas as pd
import pytest

from src.features.schema import CATEGORICAL, FEATURES, NUMERIC
from src.monitoring import drift, simulate
from src.monitoring.drift import compute_drift, psi


def bookings(seed: int, n: int = 2000, months=("January", "August")) -> pd.DataFrame:
    """Réservations fictives, toutes tirées de la même loi."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({name: rng.integers(0, 100, n) for name in NUMERIC})
    for name in CATEGORICAL:
        df[name] = rng.choice(["A", "B", "C"], n)
    df["arrival_date_month"] = rng.choice(months, n)
    return df


def test_psi_is_zero_for_identical_data():
    df = bookings(1)
    assert psi(df["adr"], df["adr"], numeric=True) == 0
    assert psi(df["hotel"], df["hotel"], numeric=False) == 0


def test_psi_matches_a_hand_calculation():
    reference = pd.Series(["A"] * 50 + ["B"] * 50)
    current = pd.Series(["A"] * 80 + ["B"] * 20)
    expected = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert psi(reference, current, numeric=False) == pytest.approx(expected)


def test_psi_with_a_mostly_constant_column():
    """days_in_waiting_list vaut presque toujours 0."""
    reference = pd.Series([0] * 990 + [5] * 10)
    current = pd.Series([0] * 500 + [5] * 500)
    assert psi(reference, reference, numeric=True) == 0
    assert psi(reference, current, numeric=True) > drift.PSI_THRESHOLD


def test_no_alert_when_nothing_changes():
    report = compute_drift(bookings(1), bookings(2))
    assert report["alert"] is False
    assert report["drift_share"] == 0
    assert set(report["features"]) == set(report["tests"]) == set(FEATURES)


@pytest.mark.parametrize("changed, alert", [(5, False), (6, True)])
def test_alert_starts_at_30_percent(changed, alert):
    """5 variables sur 17 font 29 %, 6 en font 35 %."""
    current = bookings(2)
    for name in NUMERIC[:changed]:
        current[name] = current[name] + 80
    report = compute_drift(bookings(1), current)
    assert report["drifted"] == NUMERIC[:changed]
    assert report["alert"] is alert


def test_new_category_is_detected():
    current = bookings(2)
    current["country"] = "NOUVEAU"
    report = compute_drift(bookings(1), current)
    assert report["drifted"] == ["country"]
    assert report["tests"]["country"]["p_value"] < 0.05


def test_empty_data_is_refused():
    with pytest.raises(ValueError):
        compute_drift(bookings(1), bookings(2).head(0))


def test_simulator_splits_by_month():
    simulator = simulate.DriftSimulator(bookings(1))
    assert simulator.months() == [1, 8]
    assert set(simulator.month(8)["arrival_date_month"]) == {"August"}


def test_crisis_depends_on_intensity():
    df = bookings(1)
    simulator = simulate.DriftSimulator(df)
    pd.testing.assert_frame_equal(simulator.crisis(0), df, check_dtype=False)
    strong = simulator.crisis(1)
    assert strong["lead_time"].mean() < df["lead_time"].mean()
    pd.testing.assert_frame_equal(strong, simulator.crisis(1))  # reproductible
    with pytest.raises(ValueError):
        simulator.crisis(2)


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    """Fichiers fictifs, dans un dossier temporaire."""
    bookings(1).to_csv(tmp_path / "train.csv", index=False)
    bookings(2).to_csv(tmp_path / "test.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(simulate, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(simulate, "TEST_PATH", tmp_path / "test.csv")
    return tmp_path


def test_replay_writes_the_plot(workspace):
    simulate.main([])
    assert (workspace / "reports/drift_by_month.png").exists()


@pytest.mark.parametrize("args", [["--month", "8"], ["--crisis", "1"]])
def test_command_writes_both_reports(workspace, args):
    simulate.main(args)
    report = json.loads((workspace / "reports/drift.json").read_text())
    assert {"drift_share", "alert", "features"} <= set(report)
    html = (workspace / "reports/drift_report.html").read_text(encoding="utf-8")
    assert "<html" in html.lower()


@pytest.mark.parametrize("args", [["--month", "12"], ["--crisis", "3"]])
def test_command_refuses_invalid_values(workspace, args):
    with pytest.raises(SystemExit):
        simulate.main(args)
