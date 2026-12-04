"""Prévision de l'irradiation de J+1 à partir d'un CSV des derniers jours observés."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import BUNDLE_PATH
from src.features import build_features, with_climatology


def load_bundle(path=BUNDLE_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} introuvable : lancer d'abord `python -m src.train`.")
    return joblib.load(path)


def read_history(source, bundle):
    """Lit et contrôle l'historique : 30 jours consécutifs, sans doublon ni valeur manquante."""
    history = pd.read_csv(source, usecols=bundle["input_columns"])
    history["DATE"] = pd.to_datetime(history["DATE"], format="%Y-%m-%d", errors="raise")
    if history["DATE"].duplicated().any():
        raise ValueError("Les dates doivent être uniques.")
    days = max(max(bundle["rolling_windows"]), max(bundle["lags"]) + 1)
    history = history.set_index("DATE").sort_index().tail(days)
    if len(history) != days:
        raise ValueError(f"Le fichier doit contenir au moins {days} jours.")
    if not history.index.equals(pd.date_range(end=history.index[-1], periods=days)):
        raise ValueError(f"Les {days} derniers jours doivent être consécutifs.")
    history = history.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(history.to_numpy()).all() or (history == -999).any().any():
        raise ValueError("Les observations récentes doivent contenir des valeurs valides (pas de vide ni de -999).")
    return history


def predict(source, bundle):
    """Renvoie (date prévue, prévision, borne basse, borne haute, saison)."""
    if bundle["horizon_days"] != 1:
        raise ValueError("Ce pipeline utilise un horizon de un jour.")
    history = read_history(source, bundle)
    today = history.index[-1]
    tomorrow = today + pd.Timedelta(days=1)
    x, _ = build_features(history)
    row = x.tail(1).assign(date_J=today, date_target=tomorrow)
    lookup = bundle["climatology_by_month_day"]

    def climatology(dates):
        dates = pd.DatetimeIndex(dates)
        return (dates.month * 100 + dates.day).map(lookup).to_numpy(dtype=float)

    row = with_climatology(row, climatology)
    value = float(bundle["model"].predict(row[bundle["features"]])[0])
    season = bundle.get("month_season", {}).get(tomorrow.month)
    lo_q, hi_q = bundle.get("interval_residual_quantiles", {}).get(season, (np.nan, np.nan))
    return tomorrow, value, max(0.0, value + lo_q), value + hi_q, season


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV des dernières observations (DATE + 5 variables NASA POWER)")
    args = parser.parse_args()
    try:
        bundle = load_bundle()
        date, value, low, high, season = predict(args.csv, bundle)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Erreur : {error}\n")
    level = int(100 * bundle.get("interval_level", 0.8))
    print(f"{date:%d/%m/%Y} - Irradiation prévue : {value:.3f} {bundle['target_unit']} "
          f"(intervalle {level} % : {low:.2f} – {high:.2f} ; saison {season} ; modèle {bundle.get('modele', '?')})")


if __name__ == "__main__":
    main()
