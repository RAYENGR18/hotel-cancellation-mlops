"""Métriques Prometheus de l'API, exposées sur /metrics."""

import json
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, Request
from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily

logger = logging.getLogger(__name__)

REQUESTS = Counter(
    "hotel_http_requests_total",
    "Nombre de requêtes HTTP",
    ["method", "path", "status"],
)
LATENCY = Histogram(
    "hotel_http_request_duration_seconds",
    "Durée des requêtes HTTP en secondes",
    ["method", "path"],
)
PREDICTIONS = Counter(
    "hotel_predictions_total",
    "Nombre de réservations évaluées, par résultat",
    ["result"],
)
MODEL_INFO = Gauge(
    "hotel_model_info",
    "Vaut 1 pour la version du modèle chargée",
    ["version"],
)
THRESHOLD = Gauge("hotel_decision_threshold", "Seuil de décision utilisé")

# Les deux courbes existent dès le démarrage, même sans prédiction.
PREDICTIONS.labels(result="canceled")
PREDICTIONS.labels(result="kept")


class DriftCollector:
    """Relit reports/drift.json à chaque passage de Prometheus.

    Le rapport peut donc changer sans redémarrer l'API. S'il est absent ou
    illisible, les métriques de dérive ne sont pas publiées et l'API continue.
    """

    def describe(self):
        return []

    def collect(self):
        path = Path(os.getenv("DRIFT_REPORT") or "reports/drift.json")
        share = GaugeMetricFamily(
            "hotel_drift_share", "Part des variables en dérive (0 à 1)"
        )
        psi = GaugeMetricFamily(
            "hotel_drift_psi", "PSI de chaque variable", labels=["feature"]
        )
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            share.add_metric([], float(report["drift_share"]))
            for feature, value in report.get("features", {}).items():
                psi.add_metric([feature], float(value))
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("Rapport de dérive illisible : %s", path)
            return
        yield share
        yield psi


REGISTRY.register(DriftCollector())


def set_model_metrics(version: str | None, threshold: float) -> None:
    """Publie la version du modèle et le seuil utilisés par l'API."""
    MODEL_INFO.clear()
    if version is not None:
        MODEL_INFO.labels(version=version).set(1)
    THRESHOLD.set(threshold)


def count_predictions(results: list[bool]) -> None:
    """Compte les réservations prédites annulées et maintenues."""
    canceled = sum(results)
    PREDICTIONS.labels(result="canceled").inc(canceled)
    PREDICTIONS.labels(result="kept").inc(len(results) - canceled)


def add_metrics_middleware(app: FastAPI) -> None:
    """Mesure le nombre, la durée et le statut de chaque requête."""

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = time.perf_counter()
        status = 500  # Conservé si une exception interrompt la requête.
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # On garde le modèle de route, pas l'URL : une URL inconnue ne doit
            # pas créer une nouvelle série dans Prometheus.
            route = request.scope.get("route")
            path = getattr(route, "path", "inconnu")
            if path != "/metrics":
                REQUESTS.labels(request.method, path, str(status)).inc()
                LATENCY.labels(request.method, path).observe(
                    time.perf_counter() - start
                )
