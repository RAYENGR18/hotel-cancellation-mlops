"""Détection de dérive : comparer les réservations récentes à celles de 2015-2016.

Deux mesures par variable :
    - PSI : l'ampleur du changement. C'est lui qui décide de l'alerte.
    - KS (numérique) ou chi2 (catégorie) : test statistique, à titre indicatif.
      Avec des milliers de lignes, il signale même les très petits écarts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.features.schema import CATEGORICAL, FEATURES, NUMERIC

PSI_THRESHOLD = 0.20  # Au-dessus, la variable est considérée en dérive.
SHARE_THRESHOLD = 0.30  # Alerte si au moins 30 % des variables dérivent.
BINS = 10

REPORT_JSON = Path("reports/drift.json")
REPORT_HTML = Path("reports/drift_report.html")


def _shares(reference: pd.Series, current: pd.Series, numeric: bool):
    """Répartition des deux jeux dans les mêmes classes (total = 1)."""
    if not numeric:
        categories = sorted(set(reference) | set(current))
        return tuple(
            data.value_counts(normalize=True).reindex(categories, fill_value=0)
            for data in (reference, current)
        )

    # Classes de même effectif dans la référence.
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, BINS + 1)))
    if len(edges) < 3:
        # Presque toujours la même valeur (souvent 0) : elle, ou plus grand.
        edges = np.array([edges[0], np.nextafter(edges[0], np.inf), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return tuple(
        np.histogram(data, edges)[0] / len(data) for data in (reference, current)
    )


def psi(reference: pd.Series, current: pd.Series, numeric: bool) -> float:
    """Population Stability Index : 0 si rien ne change, plus grand sinon."""
    old, new = (
        np.clip(np.asarray(share, dtype=float), 1e-4, None)
        for share in _shares(reference, current, numeric)
    )
    return float(np.sum((new - old) * np.log(new / old)))


def p_value(reference: pd.Series, current: pd.Series, numeric: bool) -> float:
    """p-valeur du test KS (numérique) ou chi2 (catégorie)."""
    if numeric:
        return float(ks_2samp(reference, current).pvalue)
    counts = pd.concat(
        [reference.value_counts(), current.value_counts()], axis=1
    ).fillna(0)
    return float(chi2_contingency(counts).pvalue)


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Compare les 17 variables et indique s'il faut alerter."""
    if reference.empty or current.empty:
        raise ValueError("Aucune réservation à comparer")

    scores, tests = {}, {}
    for name in FEATURES:
        numeric = name in NUMERIC
        scores[name] = round(psi(reference[name], current[name], numeric), 4)
        tests[name] = {
            "test": "ks" if numeric else "chi2",
            "p_value": p_value(reference[name], current[name], numeric),
        }

    drifted = [name for name, score in scores.items() if score >= PSI_THRESHOLD]
    share = len(drifted) / len(FEATURES)
    return {
        "drift_share": round(share, 4),
        "alert": share >= SHARE_THRESHOLD,
        "rows": len(current),
        "drifted": drifted,
        "features": scores,
        "tests": tests,
    }


def save_json(report: dict, path: Path = REPORT_JSON) -> None:
    """Écrit le rapport lu par l'API, puis affiché dans Grafana."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def save_html(
    reference: pd.DataFrame, current: pd.DataFrame, path: Path = REPORT_HTML
) -> None:
    """Écrit le rapport visuel Evidently, à ouvrir dans un navigateur."""
    # Import ici : Evidently est lourd et ne sert que pour ce rapport.
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=NUMERIC, categorical_columns=CATEGORICAL
    )
    old, new = (
        Dataset.from_pandas(data[FEATURES], data_definition=definition)
        for data in (reference, current)
    )
    preset = DataDriftPreset(
        method="psi", threshold=PSI_THRESHOLD, drift_share=SHARE_THRESHOLD
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Report([preset]).run(new, old).save_html(str(path))
