"""Promotion d'un modèle dans le Model Registry MLflow.

Le modèle qui porte l'alias « production » est celui que l'API utilise.

Usage (dernière version enregistrée) :
    python -m src.models.registry
"""

import logging

import mlflow
from mlflow.exceptions import MlflowException

from src.features.schema import FEATURES, TARGET
from src.models.evaluate import compute_metrics
from src.models.train import (
    MODEL_NAME,
    TEST_PATH,
    arrival_month,
    configure_mlflow,
    load_data,
)

logger = logging.getLogger(__name__)

ALIAS = "production"


def score(client, version: str, data) -> tuple[float, float]:
    """ROC-AUC, puis F1 au seuil de cette version, sur les données fournies."""
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    threshold = float(client.get_model_version(MODEL_NAME, version).tags["threshold"])
    probas = model.predict_proba(data[FEATURES])[:, 1]
    metrics = compute_metrics(data[TARGET], probas, threshold)
    return metrics["roc_auc"], metrics["f1"]


def trained_until(client, version: str) -> str:
    """Dernier mois vu à l'entraînement (décembre 2016 si l'information manque)."""
    tags = client.get_model_version(MODEL_NAME, version).tags
    return tags.get("trained_until", "2016-12")


def current_version(client) -> str | None:
    """Version actuellement en production, ou None s'il n'y en a pas."""
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
    except MlflowException:
        return None


def promote_if_better(version: str, data=None) -> bool:
    """Met la version en production si elle bat l'actuelle sur les mêmes données.

    La comparaison se fait seulement sur les mois qu'aucun des deux modèles n'a
    vus à l'entraînement. À ROC-AUC égal, le F1 départage : il dépend du seuil.
    """
    configure_mlflow()
    client = mlflow.MlflowClient()
    champion = current_version(client)
    if champion == str(version):
        return True  # Déjà en production : utile si l'étape est relancée.

    if champion is not None:
        data = load_data(TEST_PATH) if data is None else data
        seen = max(trained_until(client, v) for v in (version, champion))
        data = data[arrival_month(data) > seen]
        if data.empty:
            logger.warning("Aucun mois après %s : comparaison impossible", seen)
            return False
        new, old = score(client, version, data), score(client, champion, data)
        logger.info("Comparaison sur %d réservations après %s", len(data), seen)
        logger.info("Version %s : ROC-AUC %.4f, F1 %.4f", version, *new)
        logger.info("Version %s : ROC-AUC %.4f, F1 %.4f", champion, *old)
        if new <= old:
            logger.info("Version %s non promue", version)
            return False

    client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
    logger.info("Version %s en production", version)
    return True


def latest_version() -> str:
    """Numéro de la dernière version enregistrée."""
    configure_mlflow()
    versions = mlflow.MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise SystemExit("Aucun modèle : lancer d'abord python -m src.models.train")
    return str(max(int(v.version) for v in versions))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    promote_if_better(latest_version())
