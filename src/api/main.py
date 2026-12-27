"""API REST de prédiction des annulations de réservations.

Lancement local :
    poetry run uvicorn src.api.main:app --reload
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.metrics import (
    add_metrics_middleware,
    count_predictions,
    set_model_metrics,
)
from src.api.model import (
    DEFAULT_THRESHOLD,
    get_model_version,
    load_model,
    resolve_threshold,
)
from src.api.schemas import BatchRequest, BatchResponse, Booking, Prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Le modèle est chargé une seule fois, au démarrage du serveur.
    app.state.model = load_model()
    version = get_model_version() if app.state.model is not None else None
    # Seuil de décision : au-dessus, la réservation est jugée « à risque ».
    app.state.threshold = resolve_threshold(version.tags if version else {})
    set_model_metrics(str(version.version) if version else None, app.state.threshold)
    yield


app = FastAPI(
    title="Hotel Cancellation API",
    description="Probabilité d'annulation d'une réservation hôtelière",
    version="0.1.0",
    lifespan=lifespan,
)
add_metrics_middleware(app)


def _predict(request: Request, bookings: list[Booking]) -> list[Prediction]:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    df = pd.DataFrame([b.model_dump() for b in bookings])
    probas = model.predict_proba(df)[:, 1]
    threshold = getattr(request.app.state, "threshold", DEFAULT_THRESHOLD)
    results = [bool(p >= threshold) for p in probas]
    count_predictions(results)
    return [
        Prediction(probability=float(p), will_cancel=r) for p, r in zip(probas, results)
    ]


@app.get("/health")
def health(request: Request) -> dict:
    """Vérifie que l'API répond et indique si un modèle est chargé."""
    model = getattr(request.app.state, "model", None)
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=Prediction)
def predict(booking: Booking, request: Request) -> Prediction:
    """Prédit le risque d'annulation d'une réservation."""
    return _predict(request, [booking])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse:
    """Prédit le risque d'annulation de plusieurs réservations."""
    return BatchResponse(predictions=_predict(request, payload.bookings))


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Expose les métriques au format Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
