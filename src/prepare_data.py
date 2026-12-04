"""Étape 1 — Nettoyage de l'export NASA POWER brut.

Reprend exactement les règles du notebook notebooks/01_data_audit_cleaning.ipynb :
codes -999 -> manquant, valeurs hors bornes physiques -> manquant, doublons retirés,
calendrier quotidien complet, interpolation temporelle de trous de 3 jours au plus
(sauf précipitations), colonnes calendaires et saison simple.

Usage : python -m src.prepare_data
"""
import hashlib

import numpy as np
import pandas as pd

from src.config import CLEAN_PATH, RAW_PATH

SENTINELS = [-999, -999.0, -99, -9999]
WEATHER_VARS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "WS2M", "PRECTOTCORR"]
INTERP_VARS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "WS2M"]
MAX_GAP = 3
DRY_MONTHS = [11, 12, 1, 2, 3, 4]
FINAL_COLUMNS = ["DATE", "YEAR", "MONTH", "DAY", "DAY_OF_YEAR", "SEASON"] + WEATHER_VARS


def read_raw(path=RAW_PATH):
    """Lit l'export NASA POWER en sautant le bloc d'en-tête -BEGIN HEADER- ... -END HEADER-."""
    lines = path.read_text(encoding="utf-8").splitlines()
    end = next((i for i, line in enumerate(lines) if "END HEADER" in line), -1)
    header = "\n".join(lines[: end + 1])
    raw = pd.read_csv(path, skiprows=end + 1)
    raw.columns = raw.columns.str.strip()
    solar_max = 45.0 if "MJ" in next((l for l in header.splitlines() if "ALLSKY_SFC_SW_DWN" in l), "") else 12.5
    return raw, solar_max


def clean(raw, solar_max=12.5):
    bounds = {
        "ALLSKY_SFC_SW_DWN": (0.0, solar_max),
        "T2M": (-10.0, 50.0),
        "RH2M": (0.0, 100.0),
        "WS2M": (0.0, 30.0),
        "PRECTOTCORR": (0.0, 500.0),
    }
    log = {"lignes brutes": len(raw)}
    df = raw.copy()
    df["DATE"] = pd.to_datetime(dict(year=df["YEAR"], month=df["MO"], day=df["DY"]), errors="coerce")
    log["dates invalides"] = int(df["DATE"].isna().sum())
    df = df.dropna(subset=["DATE"])
    for c in WEATHER_VARS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    log["codes -999 -> manquant"] = int(df[WEATHER_VARS].isin(SENTINELS).sum().sum())
    df[WEATHER_VARS] = df[WEATHER_VARS].replace(SENTINELS, np.nan)
    n_phys = 0
    for c, (lo, hi) in bounds.items():
        mask = (df[c] < lo) | (df[c] > hi)
        n_phys += int(mask.sum())
        df.loc[mask, c] = np.nan
    log["hors bornes physiques -> manquant"] = n_phys

    n_before = len(df)
    df = df.drop_duplicates().drop_duplicates(subset=["DATE"], keep="first")
    log["doublons retirés"] = n_before - len(df)
    df = df.sort_values("DATE").set_index("DATE")
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", name="DATE")
    log["jours ajoutés au calendrier"] = len(full) - len(df)
    df = df.reindex(full)

    n_interp = 0
    for c in INTERP_VARS:
        was_na = df[c].isna()
        df[c] = df[c].interpolate(method="time", limit=MAX_GAP, limit_area="inside")
        n_interp += int((was_na & df[c].notna()).sum())
        df[c] = df[c].clip(*bounds[c])
    log["valeurs interpolées"] = n_interp

    df["YEAR"] = df.index.year
    df["MONTH"] = df.index.month
    df["DAY"] = df.index.day
    df["DAY_OF_YEAR"] = df.index.day_of_year
    df["SEASON"] = np.where(df["MONTH"].isin(DRY_MONTHS), "Saison sèche", "Saison des pluies")
    out = df.reset_index()[FINAL_COLUMNS]

    assert out["DATE"].is_unique and out["DATE"].is_monotonic_increasing
    assert (out["DATE"].diff().dropna() == pd.Timedelta(days=1)).all()
    for c, (lo, hi) in bounds.items():
        assert out[c].dropna().between(lo, hi).all(), c
    log["cible manquante restante"] = int(out["ALLSKY_SFC_SW_DWN"].isna().sum())
    return out, log


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    raw, solar_max = read_raw()
    out, log = clean(raw, solar_max)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CLEAN_PATH, index=False, date_format="%Y-%m-%d")
    for k, v in log.items():
        print(f"{k:35s}: {v}")
    print(f"Période : {out['DATE'].min():%Y-%m-%d} -> {out['DATE'].max():%Y-%m-%d} ({len(out)} jours)")
    print(f"Écrit : {CLEAN_PATH.relative_to(CLEAN_PATH.parents[2])}")
    print(f"SHA-256 brut    : {sha256(RAW_PATH)}")
    print(f"SHA-256 nettoyé : {sha256(CLEAN_PATH)}")


if __name__ == "__main__":
    main()
