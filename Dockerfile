# syntax=docker/dockerfile:1

# --- Étape 1 : installer les dépendances (cette étape n'est pas livrée) ---
FROM python:3.13-slim AS builder

ENV POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    POETRY_CACHE_DIR=/tmp/poetry-cache \
    POETRY_REQUESTS_TIMEOUT=120 \
    POETRY_REQUESTS_MAX_RETRIES=5

WORKDIR /app
RUN pip install --no-cache-dir poetry==2.5.1

# Copiés avant le code : tant qu'ils ne changent pas, Docker réutilise son cache.
COPY pyproject.toml poetry.lock ./

# --only main : ni les outils de dev, ni le groupe pipeline (DVC, Prefect, Evidently).
# nvidia-nccl ne sert qu'à l'entraînement sur plusieurs GPU : retiré de l'image.
# Le cache monté garde les téléchargements entre deux builds, hors de l'image.
RUN --mount=type=cache,target=/tmp/poetry-cache \
    poetry install --only main --no-root \
    && pip --python .venv/bin/python uninstall -y nvidia-nccl-cu13

# --- Étape 2 : image finale, sans Poetry ---
FROM python:3.13-slim

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# /mlflow : données du serveur MLflow, qui utilise la même image (docker-compose).
RUN useradd --create-home --uid 1000 appuser \
    && install -d -o appuser -g appuser /mlflow

WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY src ./src

USER appuser
EXPOSE 8000

# python:slim ne contient pas curl : la vérification se fait en Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
