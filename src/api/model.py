"""Chargement du modèle et de son seuil depuis le Model Registry MLflow."""

import logging
import os
import re

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5


def load_model():
    """Charge le modèle indiqué par MODEL_URI, ou renvoie None.

    Exemple : MODEL_URI="models:/hotel-cancellation@production".
    Si le modèle est introuvable, l'API démarre quand même : /health le
    signale et /predict répond 503 au lieu de planter.
    """
    uri = os.getenv("MODEL_URI")
    if not uri:
        logger.warning("MODEL_URI non défini : l'API démarre sans modèle")
        return None
    try:
        import mlflow.sklearn

        model = mlflow.sklearn.load_model(uri)
        logger.info("Modèle chargé : %s", uri)
        return model
    except Exception:
        logger.exception("Impossible de charger le modèle %s", uri)
        return None


def get_model_version():
    """Renvoie la version du registre désignée par MODEL_URI, ou None."""
    uri = os.getenv("MODEL_URI") or ""
    match = re.fullmatch(r"models:/([^/@]+)(?:@([^/@]+)|/(\d+))", uri)
    if match is None:
        return None
    name, alias, version = match.groups()
    try:
        from mlflow import MlflowClient

        client = MlflowClient()
        if alias:
            return client.get_model_version_by_alias(name, alias)
        return client.get_model_version(name, version)
    except Exception:
        logger.exception("Version du modèle introuvable : %s", uri)
        return None


def resolve_threshold(tags: dict[str, str]) -> float:
    """Choisit le seuil : variable THRESHOLD, puis tag du modèle, puis 0,5."""
    for source, value in (
        ("variable THRESHOLD", os.getenv("THRESHOLD")),
        ("tag threshold", tags.get("threshold")),
    ):
        if not value:
            continue
        try:
            threshold = float(value)
        except ValueError:
            threshold = -1.0
        if 0 <= threshold <= 1:
            return threshold
        logger.warning("Seuil ignoré (%s) : %r", source, value)
    return DEFAULT_THRESHOLD
