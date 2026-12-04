"""Métriques, fabriques de modèles et journal d'expériences."""
import csv
import getpass
import subprocess
from datetime import datetime

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import EXPERIMENTS_PATH, ROOT, SEED


# ----------------------------------------------------------------------------- métriques
def metrics(y_true, y_pred):
    """MAE, RMSE, R² et biais (moyenne de réel − prévu), en kWh/m²/jour."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred)),
            "biais": float(np.mean(y_true - y_pred))}


def block_bootstrap_gain(y_true, p_ref, p_mod, block=30, n_boot=1000, seed=SEED):
    """Gain relatif de MAE (%) du modèle sur la référence, IC 95 % par bootstrap par blocs de 30 jours."""
    y_true, p_ref, p_mod = (np.asarray(a, float) for a in (y_true, p_ref, p_mod))
    e_ref, e_mod = np.abs(y_true - p_ref), np.abs(y_true - p_mod)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    gains = 100 * (1 - e_mod[idx].mean(axis=1) / e_ref[idx].mean(axis=1))
    return 100 * (1 - e_mod.mean() / e_ref.mean()), np.percentile(gains, 2.5), np.percentile(gains, 97.5)


# ----------------------------------------------------------------------------- modèles
def make_linear(alpha=None):
    """alpha=None : moindres carrés ordinaires ; sinon Ridge. Standardisation apprise sur l'entraînement."""
    est = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return Pipeline([("scaler", StandardScaler()), ("model", est)])


GBM_SPACE = {
    "n_estimators": [200, 400, 700, 1000],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "reg_lambda": [0.1, 1.0, 5.0, 10.0, 30.0],
}


def sample_gbm_configs(n, seed=SEED):
    """Tirage aléatoire reproductible de n configurations distinctes (recherche aléatoire)."""
    rng = np.random.default_rng(seed)
    configs, seen = [], set()
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in GBM_SPACE.items()}
        key = tuple(cfg.values())
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def make_gbm(params, objective="reg:squarederror", **extra):
    return XGBRegressor(objective=objective, tree_method="hist", random_state=SEED, n_jobs=-1, **params, **extra)


def make_forest(min_samples_leaf):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=min_samples_leaf, max_features=0.5,
                                 random_state=SEED, n_jobs=-1)


# ----------------------------------------------------------------------------- journal
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def current_commit():
    """Commit courant (suffixe « +modifs » si des fichiers suivis ont changé depuis)."""
    sha = _git("rev-parse", "--short", "HEAD")
    if not sha:
        return "hors-git"
    return sha + ("+modifs" if _git("status", "--porcelain", "--untracked-files=no") else "")


class Journal:
    """Journal d'expériences : une ligne par essai, ajoutée à experiments.csv."""
    COLUMNS = ["date", "auteur", "commit", "etape", "modele", "configuration",
               "mae_validation", "rmse_validation", "observation"]

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.rows = []
        self.date = datetime.now().strftime("%Y-%m-%d %H:%M")
        self.author = _git("config", "user.name") or getpass.getuser()
        self.commit = current_commit()

    def add(self, etape, modele, configuration, scores, observation=""):
        self.rows.append({"date": self.date, "auteur": self.author, "commit": self.commit, "etape": etape,
                          "modele": modele, "configuration": configuration,
                          "mae_validation": round(scores["MAE"], 4), "rmse_validation": round(scores["RMSE"], 4),
                          "observation": observation})

    def save(self):
        if not self.enabled or not self.rows:
            return 0
        new = not EXPERIMENTS_PATH.exists()
        with EXPERIMENTS_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.COLUMNS)
            if new:
                writer.writeheader()
            writer.writerows(self.rows)
        return len(self.rows)
