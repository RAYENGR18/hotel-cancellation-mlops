"""Promotion d'un modèle dans le Model Registry MLflow.

Le modèle qui porte l'alias « production » est celui que l'API utilise.

Usage (dernière version enregistrée) :
    python -m src.models.registry
"""

import logging

import mlflow
from mlflow.exceptions import MlflowException
from sklearn.metrics import roc_auc_score

from src.features.schema import FEATURES, TARGET
from src.models.train import MODEL_NAME, TEST_PATH, configure_mlflow, load_data

logger = logging.getLogger(__name__)

ALIAS = "production"


def score(version: str, data) -> float:
    """ROC-AUC d'une version du modèle sur les données fournies."""
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    return roc_auc_score(data[TARGET], model.predict_proba(data[FEATURES])[:, 1])


def current_version(client) -> str | None:
    """Version actuellement en production, ou None s'il n'y en a pas."""
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
    except MlflowException:
        return None


def promote_if_better(version: str, data=None) -> bool:
    """Met la version en production si elle bat l'actuelle sur les mêmes données."""
    configure_mlflow()
    client = mlflow.MlflowClient()
    champion = current_version(client)
    if champion == str(version):
        return True  # Déjà en production : utile si l'étape est relancée.

    if champion is not None:
        data = load_data(TEST_PATH) if data is None else data
        new, old = score(version, data), score(champion, data)
        logger.info("ROC-AUC : v%s %.4f, v%s %.4f", version, new, champion, old)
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
