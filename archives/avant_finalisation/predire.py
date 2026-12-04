"""Prévision d'irradiation à J+1 à partir des dernières observations."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict(csv_path, bundle):
    columns = bundle["input_columns"]
    history = pd.read_csv(csv_path, usecols=columns)
    history["DATE"] = pd.to_datetime(history["DATE"], format="%Y-%m-%d", errors="raise")
    if history["DATE"].isna().any() or history["DATE"].duplicated().any():
        raise ValueError("Les dates doivent être renseignées et uniques.")

    windows = bundle["rolling_windows"]
    lags = bundle["lags"]
    days = max(max(windows), max(lags) + 1)
    history = history.set_index("DATE").sort_index().tail(days)
    if len(history) != days:
        raise ValueError(f"Le fichier doit contenir au moins {days} jours.")
    today = history.index[-1]
    if not history.index.equals(pd.date_range(end=today, periods=days)):
        raise ValueError(f"Les {days} derniers jours doivent être consécutifs.")

    history = history.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(history.to_numpy()).all() or (history == -999).any().any():
        raise ValueError("Les observations récentes doivent contenir des valeurs valides.")

    solar = history["ALLSKY_SFC_SW_DWN"]
    tomorrow = today + pd.Timedelta(days=bundle["horizon_days"])
    angle = 2 * np.pi * tomorrow.dayofyear / 365.25
    climatology = bundle["climatology_by_month_day"]
    row = {f"irr_lag{lag}": solar.iloc[-lag - 1] for lag in lags}
    row.update({f"irr_mean{window}": solar.tail(window).mean() for window in windows})
    row.update({f"{name}_J": history[name].iloc[-1] for name in columns[2:]})
    row.update(
        irr_std7=solar.tail(7).std(),
        T2M_mean3=history["T2M"].tail(3).mean(),
        RH2M_mean3=history["RH2M"].tail(3).mean(),
        PRECTOTCORR_sum3=history["PRECTOTCORR"].tail(3).sum(),
        PRECTOTCORR_sum7=history["PRECTOTCORR"].tail(7).sum(),
        doy_sin=np.sin(angle),
        doy_cos=np.cos(angle),
        clim_J1=climatology[tomorrow.month * 100 + tomorrow.day],
        anom_J=solar.iloc[-1] - climatology[today.month * 100 + today.day],
    )
    features = pd.DataFrame([row])[bundle["features"]]
    return tomorrow, float(bundle["model"].predict(features)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV des dernières observations")
    args = parser.parse_args()
    model_path = Path(__file__).with_name("modele_irradiation_xgboost.joblib")
    try:
        bundle = joblib.load(model_path)
        date, value = predict(args.csv, bundle)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Erreur : {error}\n")
    print(f"{date:%d/%m/%Y} - Irradiation prévue : {value:.3f} {bundle['target_unit']}")


if __name__ == "__main__":
    main()
