"""Flow Prefect de surveillance : mesurer la dérive et réentraîner si besoin.

Le mois choisi de 2017 joue le rôle du dernier mois reçu en production :
    1. il est comparé aux données de 2015-2016 ;
    2. en cas d'alerte, un modèle est entraîné sur tous les mois précédents ;
    3. l'ancien et le nouveau modèle sont comparés sur ce mois, qu'aucun des
       deux n'a vu. Le nouveau passe en production seulement s'il est meilleur.

Usage :
    poetry run python -m pipelines.monitoring_flow            # dernier mois
    poetry run python -m pipelines.monitoring_flow --month 3
"""

import argparse
import logging
import os

import pandas as pd

# Affiche aussi les messages de src/, par exemple les scores des deux modèles.
# À définir avant l'import de Prefect, qui lit ce réglage au démarrage.
os.environ.setdefault("PREFECT_LOGGING_EXTRA_LOGGERS", "src")
logging.getLogger("src").setLevel(logging.INFO)

from prefect import flow, get_run_logger, task  # noqa: E402

from src.models import registry, train  # noqa: E402
from src.monitoring.drift import compute_drift, save_html, save_json  # noqa: E402
from src.monitoring.simulate import DriftSimulator  # noqa: E402


@task(name="mesurer-derive")
def measure_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Calcule la dérive et écrit les deux rapports."""
    report = compute_drift(reference, current)
    save_json(report)
    save_html(reference, current)
    return report


@task(name="reentrainer", retries=2, retry_delay_seconds=30)
def retrain(known: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Entraîne sur les mois connus, teste sur le mois surveillé."""
    return train.train_and_log(known, current)


@task(name="comparer-et-promouvoir", retries=2, retry_delay_seconds=10)
def promote(version: str, current: pd.DataFrame) -> bool:
    """Garde le meilleur des deux modèles en production."""
    return registry.promote_if_better(version, current)


@flow(name="surveillance")
def monitoring_flow(month: int | None = None) -> dict:
    """Surveille un mois de 2017 (le dernier disponible par défaut)."""
    logger = get_run_logger()
    reference = train.load_data(train.TRAIN_PATH)
    simulator = DriftSimulator(train.load_data(train.TEST_PATH))
    month = simulator.months()[-1] if month is None else month
    if month not in simulator.months():
        raise ValueError(f"Mois disponibles : {simulator.months()}")
    current = simulator.month(month)

    report = measure_drift(reference, current)
    logger.info(
        "%02d/2017 : %.0f %% des variables en dérive (%s)",
        month,
        100 * report["drift_share"],
        ", ".join(report["drifted"]),
    )
    result = {"month": month, "drift_share": report["drift_share"]}
    if not report["alert"]:
        logger.info("Pas d'alerte : le modèle actuel est conservé")
        return {**result, "alert": False, "version": None, "promoted": False}

    logger.warning("ALERTE : réentraînement du modèle")
    previous = [simulator.month(m) for m in simulator.months() if m < month]
    known = pd.concat([reference, *previous], ignore_index=True)
    version = retrain(known, current)["version"]
    promoted = promote(version, current)
    logger.info("Version %s %s", version, "promue" if promoted else "non promue")
    return {**result, "alert": True, "version": version, "promoted": promoted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surveillance du modèle")
    parser.add_argument("--month", type=int, help="mois de 2017 (1 à 8)")
    monitoring_flow(parser.parse_args().month)
