"""Simulateur de production : rejouer 2017, ou inventer une crise.

Usage :
    python -m src.monitoring.simulate              # 2017 mois par mois, graphique
    python -m src.monitoring.simulate --month 8    # rapport de dérive d'août 2017
    python -m src.monitoring.simulate --crisis 1   # crise (0 = aucune, 1 = forte)

--month et --crisis écrivent reports/drift.json, affiché dans Grafana, et
reports/drift_report.html, le rapport Evidently.
"""

import argparse
import calendar
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.models.train import TEST_PATH, TRAIN_PATH, load_data
from src.monitoring.drift import SHARE_THRESHOLD, compute_drift, save_html, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

SEED = 42
PLOT_PATH = Path("reports/drift_by_month.png")
MONTHS = {name: i for i, name in enumerate(calendar.month_name) if name}
LABELS = "Janv Févr Mars Avril Mai Juin Juil Août Sept Oct Nov Déc".split()


class DriftSimulator:
    """Fournit les réservations de 2017 comme si elles arrivaient en production."""

    def __init__(self, production: pd.DataFrame):
        self.production = production
        self._month = production["arrival_date_month"].map(MONTHS)

    def months(self) -> list[int]:
        """Mois disponibles, dans l'ordre."""
        return sorted(self._month.unique().tolist())

    def month(self, number: int) -> pd.DataFrame:
        """Réservations dont l'arrivée est prévue ce mois-là."""
        return self.production[self._month == number]

    def crisis(self, intensity: float = 1.0) -> pd.DataFrame:
        """Réservations de 2017 modifiées comme lors d'une crise du tourisme.

        Prix en hausse, réservations de dernière minute, séjours courts, plus de
        ventes en ligne et d'offres sans acompte.
        """
        if not 0 <= intensity <= 1:
            raise ValueError("L'intensité doit être entre 0 et 1")
        df = self.production.copy()
        rng = np.random.default_rng(SEED)

        def some(share: float) -> np.ndarray:
            """Choisit au hasard une part des lignes, selon l'intensité."""
            return rng.random(len(df)) < share * intensity

        noise = rng.normal(0, 5 * intensity, len(df))
        df["adr"] = (df["adr"] * (1 + 0.25 * intensity) + noise).clip(lower=0)
        df["lead_time"] = (df["lead_time"] * (1 - 0.6 * intensity)).astype(int)
        df.loc[some(0.5), ["market_segment", "distribution_channel"]] = [
            "Online TA",
            "TA/TO",
        ]
        df.loc[some(0.6), "deposit_type"] = "No Deposit"
        df.loc[some(0.5), "customer_type"] = "Transient"
        df.loc[some(0.5), ["stays_in_week_nights", "stays_in_weekend_nights"]] = [1, 0]
        df.loc[some(0.4), "meal"] = "SC"
        return df


def replay(reference: pd.DataFrame, simulator: DriftSimulator) -> dict[int, dict]:
    """Calcule la dérive de chaque mois de 2017."""
    return {
        month: compute_drift(reference, simulator.month(month))
        for month in simulator.months()
    }


def save_plot(reports: dict[int, dict], path: Path = PLOT_PATH) -> None:
    """Graphique : part des variables en dérive, mois par mois."""
    names = [LABELS[month - 1] for month in reports]
    shares = [100 * report["drift_share"] for report in reports.values()]
    colors = ["#c0504d" if r["alert"] else "#7a9e87" for r in reports.values()]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, shares, color=colors)
    ax.bar_label(bars, fmt="%.0f %%")
    limit = 100 * SHARE_THRESHOLD
    ax.axhline(limit, linestyle="--", color="grey", label=f"Alerte ({limit:.0f} %)")
    ax.set(
        ylabel="Variables en dérive (%)",
        title="Dérive de 2017 par rapport à 2015-2016",
        ylim=(0, max(*shares, limit) * 1.2),
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def log_report(name: str, report: dict) -> None:
    """Résume un rapport en une ligne."""
    logger.info(
        "%s : %.0f %% des variables en dérive%s %s",
        name,
        100 * report["drift_share"],
        " | ALERTE" if report["alert"] else "",
        ", ".join(report["drifted"]),
    )


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Simulateur de dérive")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--month", type=int, help="mois de 2017 (1 à 8)")
    choice.add_argument("--crisis", type=float, help="intensité, de 0 à 1")
    args = parser.parse_args(argv)

    reference = load_data(TRAIN_PATH)
    simulator = DriftSimulator(load_data(TEST_PATH))

    if args.month is None and args.crisis is None:
        reports = replay(reference, simulator)
        for month, report in reports.items():
            log_report(f"{month:02d}/2017", report)
        save_plot(reports)
        return

    if args.month is not None:
        if args.month not in simulator.months():
            parser.error(f"mois disponibles : {simulator.months()}")
        name, current = f"{args.month:02d}/2017", simulator.month(args.month)
    else:
        if not 0 <= args.crisis <= 1:
            parser.error("--crisis doit être entre 0 et 1")
        name, current = f"Crise {args.crisis:g}", simulator.crisis(args.crisis)

    report = compute_drift(reference, current)
    log_report(name, report)
    save_json(report)
    save_html(reference, current)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
