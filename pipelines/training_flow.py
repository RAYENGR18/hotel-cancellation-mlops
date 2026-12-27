"""Flow Prefect d'entraînement : préparer, entraîner, évaluer, promouvoir.

Lancement direct, sans planification :
    poetry run python -m pipelines.training_flow

Lancement planifié : voir prefect.yaml.
"""

import math

from prefect import flow, get_run_logger, task

from src.data import make_dataset


@task(name="preparer", retries=2, retry_delay_seconds=10)
def prepare_data() -> None:
    """Nettoie les données brutes et écrit les fichiers train et production."""
    # Liste vide : ne pas lire les arguments de la ligne de commande de Prefect.
    make_dataset.main([])


@task(name="entrainer", retries=2, retry_delay_seconds=30)
def train_model() -> dict:
    """Entraîne les modèles et enregistre le meilleur dans MLflow."""
    # Import ici : le flow se charge même si le module n'est pas disponible.
    from src.models.train import train_and_log

    return train_and_log()


@task(name="evaluer")
def evaluate_model(result: dict) -> dict[str, float]:
    """Vérifie que les métriques sont utilisables avant toute promotion.

    Pas de nouvel essai : une métrique invalide le resterait.
    """
    metrics = result["metrics"]
    if not metrics:
        raise ValueError("Aucune métrique : le modèle ne peut pas être évalué")
    invalid = [name for name, value in metrics.items() if not math.isfinite(value)]
    if invalid:
        raise ValueError(f"Métriques invalides : {', '.join(invalid)}")

    logger = get_run_logger()
    logger.info("Version %s, seuil %s", result["version"], result["threshold"])
    for name, value in metrics.items():
        logger.info("%s = %.3f", name, value)
    return metrics


@task(name="promouvoir", retries=2, retry_delay_seconds=10)
def promote_model(version: str) -> bool:
    """Met le modèle en production s'il est meilleur que l'actuel."""
    from src.models.registry import promote_if_better

    return promote_if_better(version)


@flow(name="entrainement")
def training_flow() -> dict:
    """Enchaîne les quatre étapes. Un échec arrête le flow avant la promotion."""
    prepare_data()
    result = train_model()
    metrics = evaluate_model(result)
    version = str(result["version"])
    promoted = promote_model(version)
    get_run_logger().info(
        "Version %s %s", version, "promue" if promoted else "non promue"
    )
    return {"version": version, "metrics": metrics, "promoted": promoted}


if __name__ == "__main__":
    training_flow()
