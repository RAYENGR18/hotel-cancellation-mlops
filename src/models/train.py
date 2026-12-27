"""Entraînement : comparer trois modèles et enregistrer le meilleur dans MLflow.

Les données sont utilisées dans l'ordre du temps :
    1. jusqu'à août 2016      : entraînement des trois modèles ;
    2. septembre à déc. 2016  : validation (choix du modèle et du seuil) ;
    3. 2017                   : test, jamais utilisé pour choisir quoi que ce soit.

Usage :
    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python -m src.models.train
"""

import json
import logging
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET
from src.models.evaluate import choose_threshold, compute_metrics, save_plots

logger = logging.getLogger(__name__)

MODEL_NAME = "hotel-cancellation"
EXPERIMENT = "hotel-cancellation"
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/production.csv")
REPORTS_DIR = Path("reports")

VALIDATION_YEAR = 2016
VALIDATION_MONTHS = ["September", "October", "November", "December"]
SEED = 42


def configure_mlflow() -> None:
    """Choisit le serveur MLflow, ou un fichier local s'il n'est pas indiqué."""
    # MLflow affiche des emojis que la console Windows ne sait pas toujours écrire.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db")


def load_data(path: Path) -> pd.DataFrame:
    """Lit un fichier préparé par src/data/make_dataset.py."""
    # keep_default_na=False : « NA » est ici un code pays, pas une valeur vide.
    return pd.read_csv(path, keep_default_na=False)


def split_validation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Garde la fin de 2016 pour la validation, le reste pour l'entraînement."""
    is_validation = (df["arrival_date_year"] == VALIDATION_YEAR) & df[
        "arrival_date_month"
    ].isin(VALIDATION_MONTHS)
    return df[~is_validation], df[is_validation]


def candidates() -> dict:
    """Les trois algorithmes comparés."""
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
        ),
    }


def build_pipeline(estimator) -> Pipeline:
    """Assemble le prétraitement et l'algorithme dans un seul objet.

    L'API peut ainsi envoyer les champs bruts : le modèle fait le reste.
    """
    preprocessing = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            # Les catégories rares ou inconnues sont regroupées.
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline([("preprocessing", preprocessing), ("model", estimator)])


def compare_models(fit: pd.DataFrame, valid: pd.DataFrame) -> tuple[str, float]:
    """Entraîne chaque modèle, puis renvoie le meilleur nom et son seuil."""
    results = {}
    for name, estimator in candidates().items():
        with mlflow.start_run(run_name=name, nested=True):
            pipeline = build_pipeline(estimator).fit(fit[FEATURES], fit[TARGET])
            probas = pipeline.predict_proba(valid[FEATURES])[:, 1]
            threshold = choose_threshold(valid[TARGET], probas)
            metrics = compute_metrics(valid[TARGET], probas, threshold)

            params = {k: v for k, v in estimator.get_params().items() if v is not None}
            mlflow.log_params({"algorithm": name, "threshold": threshold, **params})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        logger.info("%s, validation : %s", name, metrics)
        results[name] = (metrics["roc_auc"], threshold)

    best = max(results, key=lambda name: results[name][0])
    return best, results[best][1]


def train_and_log() -> dict:
    """Compare, réentraîne le meilleur modèle et l'enregistre dans MLflow.

    Renvoie la version enregistrée, son seuil et ses métriques sur 2017.
    """
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT)
    train, test = load_data(TRAIN_PATH), load_data(TEST_PATH)
    fit, valid = split_validation(train)

    with mlflow.start_run(run_name="entrainement"):
        best, threshold = compare_models(fit, valid)

        # Le meilleur modèle est réentraîné sur toutes les données 2015-2016.
        pipeline = build_pipeline(candidates()[best])
        pipeline.fit(train[FEATURES], train[TARGET])
        probas = pipeline.predict_proba(test[FEATURES])[:, 1]
        metrics = compute_metrics(test[TARGET], probas, threshold)

        mlflow.log_params(
            {"algorithm": best, "threshold": threshold, "train_rows": len(train)}
        )
        mlflow.log_metrics(metrics)
        for path in save_plots(test[TARGET], probas, threshold, REPORTS_DIR):
            mlflow.log_artifact(str(path))

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(train[FEATURES], probas),
            # Le format par défaut de MLflow refuse les modèles XGBoost.
            serialization_format="cloudpickle",
        )

    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version, "threshold", str(threshold))
    client.set_model_version_tag(MODEL_NAME, version, "algorithm", best)

    report = {"algorithm": best, "threshold": threshold, **metrics}
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("Version %s (%s), test 2017 : %s", version, best, metrics)
    return {"version": version, "threshold": threshold, "metrics": metrics}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    train_and_log()
