"""Variables utilisées par le modèle : une seule liste pour tout le projet.

Ce sont exactement les champs acceptés par l'API (src/api/schemas.py). Un test
vérifie que les deux listes restent identiques.
"""

TARGET = "is_canceled"

NUMERIC = [
    "lead_time",
    "adr",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "previous_cancellations",
    "days_in_waiting_list",
    "total_of_special_requests",
]

CATEGORICAL = [
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type",
    "reserved_room_type",
    "country",
]

FEATURES = NUMERIC + CATEGORICAL
