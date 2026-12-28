"""Calcul des métriques, choix du seuil et graphiques d'évaluation."""

from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")  # Pas de fenêtre : les images sont écrites dans des fichiers.
import matplotlib.pyplot as plt  # noqa: E402

# Objectif métier du SYNOPSIS : détecter 75 % des annulations. Viser plus haut
# ajoute des fausses alertes et fait passer la précision sous l'objectif de 65 %.
TARGET_RECALL = 0.75


def choose_threshold(y_true, probas, target_recall: float = TARGET_RECALL) -> float:
    """Renvoie le seuil le plus haut qui atteint encore le rappel demandé.

    Plus le seuil est haut, moins il y a de fausses alertes : c'est donc le
    seuil le plus précis parmi ceux qui respectent l'objectif de rappel.
    """
    _, recall, thresholds = precision_recall_curve(y_true, probas)
    valid = thresholds[recall[:-1] >= target_recall]
    # Arrondi vers le bas, pour ne pas repasser sous le rappel demandé.
    return float(np.floor(float(valid.max()) * 1000) / 1000)


def compute_metrics(y_true, probas, threshold: float) -> dict[str, float]:
    """Calcule les quatre métriques du projet au seuil donné."""
    predictions = np.asarray(probas) >= threshold
    metrics = {
        "roc_auc": roc_auc_score(y_true, probas),
        "f1": f1_score(y_true, predictions),
        "recall": recall_score(y_true, predictions),
        "precision": precision_score(y_true, predictions),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def save_plots(y_true, probas, threshold: float, out_dir: Path) -> list[Path]:
    """Écrit la matrice de confusion et la courbe ROC en PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = np.asarray(probas) >= threshold

    matrix_path = out_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        np.asarray(y_true, dtype=bool),
        predictions,
        display_labels=["Honorée", "Annulée"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set(xlabel="Prédiction", ylabel="Réalité", title=f"Seuil {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(matrix_path, dpi=120)
    plt.close(fig)

    roc_path = out_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(5.5, 5))
    RocCurveDisplay.from_predictions(y_true, probas, name="Modèle", ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set(
        xlabel="Taux de fausses alertes",
        ylabel="Rappel",
        title="Courbe ROC, réservations 2017",
    )
    fig.tight_layout()
    fig.savefig(roc_path, dpi=120)
    plt.close(fig)
    return [matrix_path, roc_path]
