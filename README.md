# Plateforme MLOps de prédiction des annulations de réservations hôtelières

[![CI](https://github.com/RAYENGR18/hotel-cancellation-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RAYENGR18/hotel-cancellation-mlops/actions/workflows/ci.yml)

Projet de fin de module MLOps (session 2026-2027), réalisé en binôme par Rayen Gragba et Chedi Trabelsi.

## Objectif

Prédire, pour chaque nouvelle réservation, la probabilité qu'elle soit annulée. L'hôtel peut ainsi demander un acompte, relancer le client ou ajuster son surbooking. Le cadrage complet est dans [SYNOPSIS.md](SYNOPSIS.md).

Le projet couvre tout le cycle de vie du modèle :

1. préparer les données et comparer trois modèles ;
2. mettre le meilleur en production et le servir par une API ;
3. surveiller l'API et la dérive des données ;
4. réentraîner en cas d'alerte, puis déployer la nouvelle version sans coupure.

## Résultats

Modèle de référence : Random Forest, entraîné sur 2015-2016 et testé sur 2017.

| Métrique | Objectif | Résultat |
|---|---|---|
| ROC-AUC | 0,85 | **0,857** |
| F1 | 0,70 | **0,721** |
| Rappel | 0,75 | **0,799** |
| Précision | 0,65 | **0,657** |

Le seuil de décision (0,253) est choisi sur les quatre derniers mois de 2016. Les valeurs sont dans [reports/metrics.json](reports/metrics.json). Elles peuvent varier de quelques millièmes d'un ordinateur à l'autre.

## Données

*Hotel Booking Demand* (Antonio, Almeida & Nunes, 2019), licence CC BY 4.0 : 119 390 réservations et 32 colonnes, pour deux hôtels au Portugal entre juillet 2015 et août 2017.

Source : <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand>

Le découpage est temporel : les arrivées 2015-2016 servent à l'entraînement, celles de 2017 simulent le flux de production.

## Architecture

```mermaid
flowchart LR
    B2[("Backblaze B2<br>données DVC")] --> TRAIN["Entraînement<br>Prefect"]
    TRAIN --> MLF["MLflow<br>suivi et registre"]
    MLF --> API["API Blue / Green<br>FastAPI"]
    CLIENT(["Hôtel"]) --> UI["Interface<br>Streamlit"] --> NGINX["Nginx"] --> API
    API --> PROM["Prometheus"] --> GRAF["Grafana"]
    B2 --> DRIFT["Surveillance<br>PSI, Evidently"]
    DRIFT -- "rapport de dérive" --> API
    DRIFT -- "alerte : réentraînement" --> MLF
    GIT["GitHub Actions<br>tests et rapport CML"] -. "vérifie chaque PR" .-> API
```

## Outils

| Besoin | Outil |
|---|---|
| Versions des données | DVC |
| Suivi des entraînements et registre des modèles | MLflow |
| API | FastAPI, Pydantic |
| Interface | Streamlit |
| Conteneurs et déploiement Blue/Green | Docker Compose, Nginx |
| Orchestration | Prefect |
| Surveillance et alerte | Prometheus, Grafana |
| Dérive des données | PSI, Evidently |
| Intégration continue et rapport de modèle | GitHub Actions, CML |

## Structure du projet

```
data/         Données brutes et préparées (suivies par DVC, pas par Git)
deployment/   Configuration de Nginx
monitoring/   Configuration de Prometheus et de Grafana
pipelines/    Flows Prefect, déploiement Blue/Green, rapport CML
reports/      Métriques, graphiques et rapports de dérive
screenshots/  Captures d'écran
src/          Code source (api, data, features, models, monitoring, ui)
tests/        Tests unitaires Pytest

docker-compose.yml  API (deux copies), Nginx, MLflow, Prometheus et Grafana
dvc.yaml            Étapes : préparer, entraîner, mesurer la dérive
prefect.yaml        Déploiement et planification des flows
```

## Démarrage rapide

Prérequis : Python 3.12 ou 3.13, [Poetry](https://python-poetry.org) et [Docker Desktop](https://www.docker.com/products/docker-desktop/), qui doit être ouvert. Sous Windows, utiliser Git Bash.

**1. Installer le projet**

```bash
git clone https://github.com/RAYENGR18/hotel-cancellation-mlops.git
cd hotel-cancellation-mlops
poetry install
```

Sans Poetry : `pip install -r requirements.txt` dans un environnement virtuel, puis retirer `poetry run` des commandes.

**2. Ajouter les données**

Membres du binôme : les données sont dans un bucket privé Backblaze B2, suivi par DVC. Enregistrer sa clé une seule fois, puis télécharger :

```bash
poetry run dvc remote modify --local b2 access_key_id <keyID>
poetry run dvc remote modify --local b2 secret_access_key <applicationKey>
poetry run dvc pull
```

`--local` écrit la clé dans `.dvc/config.local`, que Git ignore : elle ne doit jamais être partagée ni commitée.

Sans clé : télécharger `hotel_bookings.csv` depuis Kaggle (lien ci-dessus) et le placer dans `data/raw/`.

**3. Démarrer les services**

```bash
docker compose up -d --build
docker compose ps
```

La première construction télécharge plusieurs centaines de Mo.

**4. Entraîner le modèle et le mettre en service**

Au premier lancement, MLflow est vide et l'API démarre sans modèle.

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
poetry run python -m pipelines.training_flow      # prépare, entraîne, évalue, promeut
poetry run python -m pipelines.blue_green deploy  # l'API charge le nouveau modèle
```

Sans la ligne `export`, les modèles sont enregistrés dans un fichier local que l'API ne lit pas. Elle est à refaire dans chaque nouveau terminal.

## Services

| Service | Adresse | Rôle |
|---|---|---|
| API | <http://localhost:8000/docs> | Prédire le risque d'annulation |
| MLflow | <http://127.0.0.1:5000> | Suivre les entraînements et les versions du modèle |
| Prometheus | <http://localhost:9090/alerts> | Collecter les métriques et déclencher l'alerte de dérive |
| Grafana | <http://localhost:3001/d/hotel-cancellation> | Afficher le tableau de bord |

```bash
docker compose logs api-blue api-green    # messages des deux copies de l'API
docker compose down                       # arrête tout et garde les données
```

> `docker compose down -v` supprime aussi les volumes, donc les modèles enregistrés dans MLflow.

Aucun réglage n'est obligatoire. Pour en changer un, copier `.env.example` en `.env`.

## Interface

Une page web pour évaluer une réservation, sans écrire de JSON. Elle ne contient aucun modèle : elle envoie la réservation à l'API et affiche sa réponse. L'API doit être démarrée.

```bash
poetry run streamlit run src/ui/app.py    # http://127.0.0.1:8501
```

Deux exemples sont déjà prêts, une réservation risquée et une réservation sûre. Chaque évaluation apparaît dans Grafana. Pour utiliser une autre adresse d'API : `export API_URL=http://...`.

## API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"hotel": "City Hotel", "lead_time": 120, "adr": 95, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2, "children": 0, "previous_cancellations": 0, "days_in_waiting_list": 0, "total_of_special_requests": 1, "meal": "BB", "market_segment": "Online TA", "distribution_channel": "TA/TO", "deposit_type": "No Deposit", "customer_type": "Transient", "reserved_room_type": "A", "country": "PRT"}'
```

Une donnée invalide renvoie une erreur 422. Sans modèle, `/health` répond `"model_loaded": false` et `/predict` renvoie une erreur 503.

![Documentation interactive de l'API](screenshots/10_api_swagger_docs.jpg)

## Modèles dans MLflow

Chaque entraînement compare une régression logistique, un Random Forest et XGBoost, puis enregistre le meilleur. L'API charge la version qui porte l'alias `production` ; son seuil est lu dans le tag `threshold`.

Une nouvelle version est promue seulement si elle bat l'actuelle sur des mois qu'aucune des deux n'a vus.

![Versions du modèle dans MLflow](screenshots/24_mlflow_model_registry.png)

## Dérive et réentraînement

Le flow `surveillance` compare un mois de 2017 aux données de 2015-2016. Une variable est en dérive si son PSI atteint 0,20. L'alerte se déclenche quand au moins 30 % des variables sont en dérive.

```bash
poetry run python -m pipelines.monitoring_flow --month 3    # mars : 6 %, pas d'alerte
poetry run python -m pipelines.monitoring_flow --month 8    # août : 47 %, réentraînement
poetry run python -m pipelines.blue_green deploy            # met la nouvelle version en service
```

![Dérive mois par mois en 2017](reports/drift_by_month.png)

En août 2017, le modèle réentraîné sur les données allant jusqu'à juillet fait mieux que l'ancien. Mesure sur 4 923 réservations d'août, jamais vues par les deux modèles :

| Modèle | ROC-AUC | F1 |
|---|---|---|
| Ancien (données jusqu'à décembre 2016) | 0,778 | 0,620 |
| **Réentraîné (données jusqu'à juillet 2017)** | **0,833** | **0,688** |

Pour mesurer la dérive sans réentraîner, ou simuler une crise :

```bash
poetry run python -m src.monitoring.simulate --month 8
poetry run python -m src.monitoring.simulate --crisis 1    # de 0 (aucune) à 1 (forte)
```

Ces commandes écrivent `reports/drift.json`, affiché dans Grafana, et `reports/drift_report.html`, le rapport Evidently.

## Déploiement Blue/Green

Deux copies de l'API tournent. Nginx envoie les requêtes à une seule. La nouvelle version est installée sur l'autre, vérifiée, puis activée. Une version qui ne répond pas ou qui n'a pas de modèle est refusée.

```bash
poetry run python -m pipelines.blue_green status      # copie active et état des deux
poetry run python -m pipelines.blue_green deploy      # installe, vérifie, puis bascule
poetry run python -m pipelines.blue_green rollback    # revient à l'autre copie
```

L'en-tête `X-API-Color` de chaque réponse indique la copie qui a répondu. Lors du test complet (deux déploiements, un réentraînement et deux retours en arrière), 1 822 prédictions ont été envoyées sans aucune erreur.

## Surveillance

Prometheus lit les métriques de l'API toutes les 5 secondes : requêtes, erreurs, latence, prédictions, version du modèle et dérive. Grafana les affiche sans connexion.

![Tableau de bord Grafana avec la dérive d'août 2017](screenshots/22_grafana_derive_aout_2017.png)

*Dérive d'août 2017 et trafic de test. `blue` sert la version 3, `green` garde la version 2. La latence monte pendant le réentraînement, lancé sur le même ordinateur.*

![Alerte de dérive dans Prometheus](screenshots/23_prometheus_alerte_derive.png)

## Planification avec Prefect

| Flow | Date | Rôle |
|---|---|---|
| `entrainement` | le 1er du mois à 3 h | préparer, entraîner, évaluer, promouvoir |
| `surveillance` | le 1er du mois à 4 h | mesurer la dérive, réentraîner en cas d'alerte |

La mise en service avec Blue/Green reste manuelle. Prefect se lance depuis la racine du projet :

```bash
# Terminal 1 : serveur et interface, http://127.0.0.1:4200
poetry run prefect server start

# Terminal 2 : déploiement, puis worker (à laisser ouvert)
poetry run prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
poetry run prefect work-pool create hotel-pool --type process    # une seule fois
poetry run prefect --no-prompt deploy --all
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
poetry run prefect worker start --pool hotel-pool

# Terminal 3 : lancer un flow sans attendre la date prévue
poetry run prefect deployment run entrainement/entrainement-mensuel
```

Pour revenir ensuite au lancement direct, sans serveur : `poetry run prefect config unset PREFECT_API_URL`.

![Exécution du flow d'entraînement dans Prefect](screenshots/25_prefect_flow_entrainement.png)

## Tests et intégration continue

```bash
poetry run black --check src tests pipelines
poetry run flake8 src tests pipelines
poetry run pytest --cov-fail-under=75
```

GitHub Actions lance ces trois vérifications sur chaque Pull Request. CML y ajoute un commentaire avec les métriques, la matrice de confusion et la courbe ROC enregistrées dans `reports/`.

`poetry run dvc repro` relance les étapes de `dvc.yaml` dont les entrées ont changé.

## Limites

- Le stockage DVC est privé : sans clé, les données brutes sont à télécharger depuis Kaggle.
- MLflow est local : chaque membre du binôme a son propre historique.
- 2017 sert de production simulée. La dérive d'août vient en partie de la saison.
- La variable `country` semble parfois corrigée à l'arrivée du client : le score réel pourrait être un peu plus bas.
- L'API n'a ni authentification ni HTTPS : elle est prévue pour un usage local.
