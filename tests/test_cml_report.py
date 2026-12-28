"""Tests du rapport CML publié sur les Pull Requests."""

import json

import pytest

from pipelines import cml_report
from pipelines.cml_report import build_report, main

METRICS = {
    "algorithm": "random_forest",
    "threshold": 0.214,
    "roc_auc": 0.8567,
    "f1": 0.7133,
    "recall": 0.75,
    "precision": 0.6184,
}


def test_report_compares_metrics_to_targets():
    report = build_report(METRICS, "https://exemple.test/reports")
    assert "**3 objectifs atteints sur 4**" in report
    assert "| ROC-AUC | 0,850 | 0,857 | ✅ Atteint |" in report
    assert "| Précision | 0,650 | 0,618 | ❌ Non atteint |" in report


def test_target_is_reached_when_equal():
    report = build_report(METRICS, "https://exemple.test/reports")
    assert "| Rappel | 0,750 | 0,750 | ✅ Atteint |" in report


def test_report_shows_both_images():
    report = build_report(METRICS, "https://exemple.test/reports")
    assert "(https://exemple.test/reports/confusion_matrix.png)" in report
    assert "(https://exemple.test/reports/roc_curve.png)" in report


def test_missing_metric_is_an_error():
    with pytest.raises(KeyError):
        build_report({"algorithm": "x", "threshold": 0.5}, "https://exemple.test")


def test_main_prints_the_report(monkeypatch, tmp_path, capsys):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(METRICS))
    monkeypatch.setattr(cml_report, "METRICS_PATH", path)
    main(["https://exemple.test/reports/"])
    output = capsys.readouterr().out
    assert output.startswith("## Rapport du modèle")
    assert "reports//" not in output


def test_main_needs_the_images_address():
    with pytest.raises(SystemExit):
        main([])
