"""Chargement des données nettoyées, table de modélisation et découpage figé."""
import numpy as np
import pandas as pd

from src.config import CLEAN_PATH, DRY_FRAC, SEED, SPLIT_PATH, WET_FRAC
from src.features import ALL_VARS, LAGS, METEO, ROLL_WINDOWS, TARGET, build_features, fit_climatology, with_climatology

FEATURE_GROUPS = {
    "retards irradiation": [f"irr_lag{k}" for k in LAGS],
    "moyennes mobiles irradiation": [f"irr_mean{w}" for w in ROLL_WINDOWS] + ["irr_std7"],
    "météo du jour J": [f"{v}_J" for v in METEO] + ["T2M_mean3", "RH2M_mean3", "PRECTOTCORR_sum3", "PRECTOTCORR_sum7"],
    "calendrier cyclique": ["doy_sin", "doy_cos"],
}
FEATURES_BASE = [f for cols in FEATURE_GROUPS.values() for f in cols]
CLIM_FEATURES = ["clim_J1", "anom_J"]
FEATURES = FEATURES_BASE + CLIM_FEATURES
FEATURE_GROUPS_FINAL = {**FEATURE_GROUPS, "climatologie": CLIM_FEATURES}


def load_daily(path=CLEAN_PATH):
    """Charge le fichier nettoyé, vérifie qu'il est conforme et renvoie un calendrier quotidien complet."""
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancer d'abord `python -m src.prepare_data`.")
    df = pd.read_csv(path)
    missing = [c for c in ["DATE"] + ALL_VARS if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes : {missing}")
    df["DATE"] = pd.to_datetime(df["DATE"], format="%Y-%m-%d", errors="raise")
    if df["DATE"].duplicated().any():
        raise ValueError("Dates dupliquées dans le fichier nettoyé.")
    if (df[ALL_VARS] == -999).any().any():
        raise ValueError("Codes -999 présents : le fichier n'est pas nettoyé.")
    return df.sort_values("DATE").set_index("DATE")[ALL_VARS].asfreq("D")


def build_table(daily):
    """Une ligne = une situation de prévision : variables connues en J, cible = irradiation de J+1."""
    X, y = build_features(daily)
    data = X.copy()
    data["y"] = y
    data["date_J"] = data.index
    data["date_target"] = data.index + pd.Timedelta(days=1)
    return data.dropna(subset=FEATURES_BASE + ["y"]).copy()


def leakage_check(daily, n_checks=5, seed=SEED):
    """Corrompt tout le futur après une date et vérifie que les variables passées ne changent pas."""
    rng = np.random.default_rng(seed)
    X_ref, y_ref = build_features(daily)
    valid = np.flatnonzero(X_ref[FEATURES_BASE].notna().all(axis=1).to_numpy())
    cuts = rng.choice(valid[(valid > 50) & (valid < len(daily) - 10)], size=n_checks, replace=False)
    for cut in cuts:
        corrupted = daily.copy()
        corrupted.iloc[cut + 1:, :] = rng.normal(50.0, 100.0, size=corrupted.iloc[cut + 1:, :].shape)
        X_c, _ = build_features(corrupted)
        assert X_ref.iloc[:cut + 1][FEATURES_BASE].equals(X_c.iloc[:cut + 1][FEATURES_BASE]), "Fuite détectée"
    assert y_ref.equals(daily[TARGET].shift(-1).rename("y")), "La cible n'est pas l'irradiation du lendemain."
    return len(cuts)


def load_split(table):
    """Associe à chaque ligne son ensemble (train / validation / test) lu dans le fichier figé."""
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"{SPLIT_PATH} introuvable : lancer d'abord `python -m src.split`.")
    split = pd.read_csv(SPLIT_PATH, parse_dates=["date_J", "date_target"])
    merged = table.merge(split[["date_J", "ensemble"]], on="date_J", how="left", validate="one_to_one")
    merged.index = merged["date_J"].to_numpy()
    if merged["ensemble"].isna().any() or len(split) != len(table):
        raise ValueError("Le fichier de découpage ne correspond pas aux données : relancer src.split.")
    return {name: merged[merged["ensemble"] == name].drop(columns="ensemble").copy()
            for name in ("train", "validation", "test")}


def add_climatology(train_history, others):
    """Variables climatologiques sans fuite.

    Entraînement : pour une émission en année A, la climatologie n'utilise que les cibles
    des années antérieures (la première année complète sert seulement d'historique).
    Validation / test : climatologie apprise sur tout le bloc d'entraînement.
    """
    first_full_year = train_history["date_target"].min().year + 1
    blocks = []
    for year, block in train_history.groupby(train_history["date_J"].dt.year):
        if year <= first_full_year:
            continue
        history = train_history.loc[train_history["date_target"].dt.year < year]
        blocks.append(with_climatology(block, fit_climatology(history["date_target"], history["y"])))
    train = pd.concat(blocks)
    clim_predict = fit_climatology(train_history["date_target"], train_history["y"])
    return train, [with_climatology(o, clim_predict) for o in others], clim_predict


def month_to_season(daily, start, end):
    """Classe chaque mois en saison sèche / transition / pluvieuse d'après la pluie de la période donnée."""
    rain = daily.loc[start:end, "PRECTOTCORR"].dropna()
    monthly = rain.groupby(rain.index.month).mean() * 30.4
    frac = monthly / monthly.sum()
    return frac.apply(lambda f: "sèche" if f < DRY_FRAC else ("pluvieuse" if f >= WET_FRAC else "transition")).to_dict()
