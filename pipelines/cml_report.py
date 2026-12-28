"""Rapport CML : compare les métriques du modèle aux objectifs du projet.

Le texte est écrit en Markdown, puis publié par .github/workflows/cml.yml en
commentaire de la Pull Request. Bibliothèque standard seulement : le workflow
n'a pas besoin d'installer le projet.

Usage :
    python pipelines/cml_report.py <adresse des images> > rapport.md
"""

import json
import sys
from pathlib import Path

METRICS_PATH = Path("reports/metrics.json")

# Objectifs du SYNOPSIS (parties 2 et 3) : clé, nom affiché, minimum attendu.
TARGETS = [
    ("roc_auc", "ROC-AUC", 0.85),
    ("f1", "F1-score", 0.70),
    ("recall", "Rappel", 0.75),
    ("precision", "Précision", 0.65),
]


def number(value: float) -> str:
    """Écrit un nombre avec trois décimales et une virgule."""
    return f"{value:.3f}".replace(".", ",")


def build_report(metrics: dict, images_url: str) -> str:
    """Construit le commentaire à partir des métriques et de l'adresse des images."""
    rows, reached = [], 0
    for key, label, target in TARGETS:
        ok = metrics[key] >= target
        reached += ok
        state = "✅ Atteint" if ok else "❌ Non atteint"
        rows.append(
            f"| {label} | {number(target)} | {number(metrics[key])} | {state} |"
        )

    return "\n".join(
        [
            "## Rapport du modèle",
            "",
            f"**{reached} objectifs atteints sur {len(TARGETS)}**, "
            "mesurés sur les réservations de 2017.",
            "",
            "| Mesure | Objectif | Résultat | État |",
            "|---|---|---|---|",
            *rows,
            "",
            f"Modèle : `{metrics['algorithm']}`, "
            f"seuil de décision : {number(metrics['threshold'])}",
            "",
            "| Matrice de confusion | Courbe ROC |",
            "|---|---|",
            f"| ![Matrice de confusion]({images_url}/confusion_matrix.png) "
            f"| ![Courbe ROC]({images_url}/roc_curve.png) |",
            "",
            "_Résultats lus dans `reports/` : le modèle n'est pas réentraîné ici._",
            "",
        ]
    )


def main(argv: list[str]) -> None:
    """Affiche le rapport du modèle présent dans le dépôt."""
    if len(argv) != 1:
        raise SystemExit("Usage : python pipelines/cml_report.py <adresse des images>")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print(build_report(metrics, argv[0].rstrip("/")))


if __name__ == "__main__":
    main(sys.argv[1:])
