"""Variables et climatologie communes à l'expérience et à la prédiction."""
import numpy as np
import pandas as pd

TARGET = "ALLSKY_SFC_SW_DWN"
METEO = ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]
ALL_VARS = [TARGET] + METEO
LAGS = [0, 1, 2, 3, 7]
ROLL_WINDOWS = [3, 7, 30]
calendar = pd.date_range("2001-01-01", "2001-12-31")
calendar_keys = calendar.month * 100 + calendar.day

def build_features(daily_):
    # Retourne (X, y). Ligne d'index J : variables connues au jour J (J inclus) ; y = irradiation de J+1.
    I = daily_[TARGET]
    X = pd.DataFrame(index=daily_.index)
    for k in LAGS:
        X[f"irr_lag{k}"] = I.shift(k)                                     # irradiation de J-k
    for w in ROLL_WINDOWS:
        X[f"irr_mean{w}"] = I.rolling(w, min_periods=w).mean()            # fenêtre [J-w+1, J]
    X["irr_std7"] = I.rolling(7, min_periods=7).std()
    for v in METEO:
        X[f"{v}_J"] = daily_[v]
    X["T2M_mean3"] = daily_["T2M"].rolling(3, min_periods=3).mean()
    X["RH2M_mean3"] = daily_["RH2M"].rolling(3, min_periods=3).mean()
    X["PRECTOTCORR_sum3"] = daily_["PRECTOTCORR"].rolling(3, min_periods=3).sum()
    X["PRECTOTCORR_sum7"] = daily_["PRECTOTCORR"].rolling(7, min_periods=7).sum()
    # Calendrier de la date PRÉVUE (J+1) : connu à l'avance
    target_dates = daily_.index + pd.Timedelta(days=1)
    doy = target_dates.day_of_year.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["month"] = target_dates.month.to_numpy()
    X["doy"] = doy
    X["dow"] = target_dates.dayofweek.to_numpy()
    y = I.shift(-1).rename("y")                                           # y(J) = irradiation(J+1)
    return X, y

def fit_climatology(dates, values, *, kind="doy", k=0):
    dates = pd.DatetimeIndex(dates)
    values = np.asarray(values, dtype=float)
    if kind == "month":
        means = pd.Series(values).groupby(dates.month).mean()
        return lambda d: pd.DatetimeIndex(d).month.map(means).to_numpy(dtype=float)

    means = pd.Series(values).groupby(dates.month * 100 + dates.day).mean()
    means = means.reindex(calendar_keys)
    # Interpolation de secours pour les dates absentes de l'historique.
    arr = means.interpolate(limit_direction="both").to_numpy()
    if k:
        ext = np.concatenate([arr[-k:], arr, arr[:k]])
        arr = np.convolve(ext, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    lookup = pd.Series(arr, index=calendar_keys)
    lookup.loc[229] = (lookup.loc[228] + lookup.loc[301]) / 2

    def predict(d):
        d = pd.DatetimeIndex(d)
        return (d.month * 100 + d.day).map(lookup).to_numpy(dtype=float)

    return predict

def with_climatology(frame, predict):
    return frame.assign(
        clim_J1=predict(frame["date_target"]),
        anom_J=frame["irr_lag0"] - predict(frame["date_J"]),
    )
