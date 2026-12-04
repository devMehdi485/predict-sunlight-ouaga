"""Étape 3 — Baselines, modèles et sélection, sur la VALIDATION uniquement.

Le jeu de test n'est jamais lu ici : ses lignes sont écartées dès le chargement.
Chaque essai est ajouté au journal experiments.csv (option --no-log pour un essai à blanc).

Usage : python -m src.train
"""
import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from src.config import (ALL_MODELS_PATH, BUNDLE_PATH, CLEAN_PATH, INTERVAL_LEVEL, MODELS_DIR, N_ITER_GBM,
                        OUTPUTS_DIR, SEED, SELECT_ON, UNIT)
from src.dataset import (CLIM_FEATURES, FEATURE_GROUPS_FINAL, FEATURES, add_climatology, build_table, load_daily,
                         load_split, month_to_season)
from src.features import ALL_VARS, LAGS, ROLL_WINDOWS, TARGET, fit_climatology, with_climatology
from src.models import Journal, make_forest, make_gbm, make_linear, metrics, sample_gbm_configs

np.random.seed(SEED)


def fmt_cfg(cfg):
    return " ".join(f"{k}={v}" for k, v in cfg.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-log", action="store_true", help="ne pas écrire dans experiments.csv")
    args = parser.parse_args()
    journal = Journal(enabled=not args.no_log)
    t_start = time.time()

    daily = load_daily()
    sets = load_split(build_table(daily))
    train_history, val = sets["train"], sets["validation"]          # le test n'est pas utilisé
    del sets
    y_va = val["y"].to_numpy()
    print(f"Entraînement : {len(train_history)} lignes | validation : {len(val)} lignes (test non chargé)")

    preds, scores, chosen = {}, {}, {}

    # ------------------------------------------------------------------ baseline 1 : persistance
    preds["Persistance"] = val["irr_lag0"].to_numpy()
    scores["Persistance"] = metrics(y_va, preds["Persistance"])
    journal.add("baseline", "Persistance", "demain = aujourd'hui", scores["Persistance"],
                "référence minimale ; erreur = amplitude des changements jour à jour")
    chosen["Persistance"] = "I(J+1) = I(J)"

    # ------------------------------------------------------------------ baseline 2 : climatologie
    variants = {"mois": ("month", 0), **{f"jour ±{k} j": ("doy", k) for k in (0, 3, 7, 15, 30)}}
    for name, (kind, k) in variants.items():
        fn = fit_climatology(train_history["date_target"], train_history["y"], kind=kind, k=k)
        s = metrics(y_va, fn(val["date_target"]))
        journal.add("baseline", "Climatologie", f"moyenne par {name}", s,
                    "variante de sensibilité" if name != "jour ±0 j" else "référence retenue (définition du sujet)")
    clim_predict = fit_climatology(train_history["date_target"], train_history["y"])
    preds["Climatologie"] = clim_predict(val["date_target"])
    scores["Climatologie"] = metrics(y_va, preds["Climatologie"])
    chosen["Climatologie"] = "moyenne du même jour de l'année sur 1984-2013"

    # ------------------------------------------------------------------ variables climatologiques
    train, (val,), _ = add_climatology(train_history, [val])
    y_tr = train["y"].to_numpy()
    Xtr, Xva = train[FEATURES], val[FEATURES]
    print(f"Ajustement des modèles : {len(train)} lignes ({len(train_history) - len(train)} réservées à l'historique)")

    # ------------------------------------------------------------------ modèle linéaire : ablation
    def ridge_on(cols, alpha=1.0):
        return metrics(y_va, make_linear(alpha).fit(train[cols], y_tr).predict(val[cols]))

    cum = []
    for group, cols in FEATURE_GROUPS_FINAL.items():
        cum += cols
        journal.add("ablation", "Ridge", f"alpha=1 ; familles cumulées jusqu'à « {group} » ({len(cum)} var.)",
                    ridge_on(list(cum)), "ablation cumulative")
    full = ridge_on(FEATURES)
    for group in FEATURE_GROUPS_FINAL:
        cols = [c for g, cc in FEATURE_GROUPS_FINAL.items() if g != group for c in cc]
        s = ridge_on(cols)
        journal.add("ablation", "Ridge", f"alpha=1 ; sans « {group} »", s,
                    f"ΔMAE vs complet = {s['MAE'] - full['MAE']:+.4f}")

    # ------------------------------------------------------------------ MCO et Ridge
    ols = make_linear(None).fit(Xtr, y_tr)
    s_ols = metrics(y_va, ols.predict(Xva))
    journal.add("modele", "Régression linéaire (MCO)", f"{len(FEATURES)} variables standardisées", s_ols, "")
    grid = []
    for a in np.logspace(-3, 3, 25):
        grid.append({"alpha": a, **metrics(y_va, make_linear(a).fit(Xtr, y_tr).predict(Xva))})
    grid = pd.DataFrame(grid)
    best_alpha = float(grid.loc[grid[SELECT_ON].idxmin(), "alpha"])
    t0 = time.time()
    ridge = make_linear(best_alpha).fit(Xtr, y_tr)
    fit_time = {"Ridge": time.time() - t0}
    preds["Ridge"] = ridge.predict(Xva)
    scores["Ridge"] = metrics(y_va, preds["Ridge"])
    chosen["Ridge"] = f"alpha = {best_alpha:.4g}"
    journal.add("modele", "Ridge", f"alpha={best_alpha:.4g} (meilleur de 25 valeurs entre 1e-3 et 1e3)", scores["Ridge"],
                f"gain négligeable sur MCO ({s_ols['MAE'] - scores['Ridge']['MAE']:+.5f}) : colinéarité peu pénalisante")

    # ------------------------------------------------------------------ forêt aléatoire
    best_rf = None
    for leaf in (5, 20, 50):
        t0 = time.time()
        rf = make_forest(leaf).fit(Xtr, y_tr)
        dt = time.time() - t0
        p = rf.predict(Xva)
        s = metrics(y_va, p)
        journal.add("modele", "Forêt aléatoire", f"300 arbres ; min_samples_leaf={leaf} ; max_features=0.5", s,
                    f"MAE entraînement = {mean_absolute_error(y_tr, rf.predict(Xtr)):.3f} ; {dt:.0f} s")
        if best_rf is None or s[SELECT_ON] < best_rf[1][SELECT_ON]:
            best_rf = (leaf, s, p, rf, dt)
    leaf, scores["Forêt aléatoire"], preds["Forêt aléatoire"], forest, fit_time["Forêt aléatoire"] = best_rf
    chosen["Forêt aléatoire"] = f"300 arbres, min_samples_leaf = {leaf}, max_features = 0.5"

    # ------------------------------------------------------------------ gradient boosting : recherche aléatoire
    configs = sample_gbm_configs(N_ITER_GBM)
    rows = []
    t_search = time.time()
    for i, cfg in enumerate(configs):
        t0 = time.time()
        m = make_gbm(cfg).fit(Xtr, y_tr)
        dt = time.time() - t0
        s = metrics(y_va, m.predict(Xva))
        tr_mae = mean_absolute_error(y_tr, m.predict(Xtr))
        rows.append({"config": i, **cfg, "val_MAE": s["MAE"], "val_RMSE": s["RMSE"], "train_MAE": tr_mae, "temps_s": dt})
        journal.add("recherche", "XGBoost", fmt_cfg(cfg), s, f"config {i} ; MAE entraînement = {tr_mae:.3f}")
    search = pd.DataFrame(rows).sort_values(f"val_{SELECT_ON}")
    print(f"Recherche XGBoost : {len(configs)} configurations en {time.time() - t_search:.0f} s")

    # Stabilité : validation croisée temporelle des 5 meilleures (à l'intérieur de l'entraînement)
    stab = []
    for cid in search["config"].head(5):
        fold_mae = []
        for tr_idx, va_idx in TimeSeriesSplit(n_splits=4).split(Xtr):
            f_tr, f_va = train.iloc[tr_idx], train.iloc[va_idx]
            hist = train_history.loc[train_history["date_target"] <= f_tr["date_target"].max()]
            f_va = with_climatology(f_va, fit_climatology(hist["date_target"], hist["y"]))
            mdl = make_gbm(configs[cid]).fit(f_tr[FEATURES], f_tr["y"])
            fold_mae.append(mean_absolute_error(f_va["y"], mdl.predict(f_va[FEATURES])))
        stab.append({"config": cid, "cv_MAE_moy": np.mean(fold_mae), "cv_MAE_std": np.std(fold_mae)})
        journal.add("stabilite", "XGBoost", f"config {cid} ; validation croisée temporelle 4 plis (entraînement)",
                    {"MAE": np.mean(fold_mae), "RMSE": np.nan}, f"écart-type entre plis = {np.std(fold_mae):.3f}")
    search = search.merge(pd.DataFrame(stab), on="config", how="left")

    best_params = {k: configs[int(search["config"].iloc[0])][k] for k in configs[0]}
    t0 = time.time()
    gbm = make_gbm(best_params).fit(Xtr, y_tr)
    fit_time["XGBoost"] = time.time() - t0
    preds["XGBoost"] = gbm.predict(Xva)
    scores["XGBoost"] = metrics(y_va, preds["XGBoost"])
    chosen["XGBoost"] = fmt_cfg(best_params)

    # ------------------------------------------------------------------ tableau de validation et choix
    # Le prototype utilise le meilleur des deux approches prévues dans la note de cadrage
    # (linéaire vs gradient boosting). La forêt aléatoire, ajoutée ensuite, sert de contrôle :
    # elle indique si le gain non linéaire est propre au boosting ou commun aux ensembles d'arbres.
    learned = ["Ridge", "Forêt aléatoire", "XGBoost"]
    planned = ["Ridge", "XGBoost"]
    operational = min(planned, key=lambda m: scores[m][SELECT_ON])
    for m in learned:
        status = ("RETENU pour le prototype" if m == operational
                  else "contrôle exploratoire (hors sélection)" if m not in planned else "non retenu")
        journal.add("comparaison", m, chosen[m], scores[m],
                    status + f" ; gain MAE vs persistance = "
                    f"{100 * (1 - scores[m]['MAE'] / scores['Persistance']['MAE']):.1f} %")
    order = ["Persistance", "Climatologie"] + learned
    table = pd.DataFrame({m: scores[m] for m in order}).T
    table["gain_MAE_vs_persistance_pct"] = 100 * (1 - table["MAE"] / table.loc["Persistance", "MAE"])
    table["gain_RMSE_vs_persistance_pct"] = 100 * (1 - table["RMSE"] / table.loc["Persistance", "RMSE"])
    table["gain_MAE_vs_climatologie_pct"] = 100 * (1 - table["MAE"] / table.loc["Climatologie", "MAE"])
    table["configuration"] = [chosen[m] for m in order]
    print("\nVALIDATION (sélection) :")
    print(table[["MAE", "RMSE", "R2", "biais", "gain_MAE_vs_persistance_pct"]].round(4).to_string())
    print(f"Modèle retenu pour le prototype : {operational}")

    # ------------------------------------------------------------------ erreurs par saison (validation)
    month_season = month_to_season(daily, train["date_J"].min(), train["date_J"].max())
    seasons = val["date_target"].dt.month.map(month_season).to_numpy()
    rows = []
    for season in ("sèche", "transition", "pluvieuse"):
        mask = seasons == season
        for m in order:
            s = metrics(y_va[mask], preds[m][mask])
            rows.append({"saison": season, "modele": m, "n": int(mask.sum()), "MAE": s["MAE"], "RMSE": s["RMSE"]})
    by_season = pd.DataFrame(rows)

    # ------------------------------------------------------------------ intervalle de prévision (résidus de validation)
    resid = y_va - preds[operational]
    q_lo, q_hi = (1 - INTERVAL_LEVEL) / 2, 1 - (1 - INTERVAL_LEVEL) / 2
    interval = {s: (float(np.quantile(resid[seasons == s], q_lo)), float(np.quantile(resid[seasons == s], q_hi)))
                for s in set(month_season.values())}

    # ------------------------------------------------------------------ interprétation
    perm = permutation_importance(gbm, Xva, y_va, scoring="neg_mean_absolute_error", n_repeats=10,
                                  random_state=SEED, n_jobs=1)
    importances = pd.DataFrame({"variable": FEATURES, "permutation_hausse_MAE": perm.importances_mean,
                                "permutation_ecart_type": perm.importances_std,
                                "gain_xgboost": gbm.feature_importances_}).sort_values("permutation_hausse_MAE",
                                                                                       ascending=False)
    est, scaler = ridge.named_steps["model"], ridge.named_steps["scaler"]
    coefs = pd.DataFrame({"variable": FEATURES, "coef_standardise": est.coef_,
                          "coef_unite_origine": est.coef_ / scaler.scale_})
    coefs = coefs.reindex(coefs["coef_standardise"].abs().sort_values(ascending=False).index)

    # ------------------------------------------------------------------ export
    OUTPUTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUTS_DIR / "metriques_validation.csv", index_label="modele")
    by_season.to_csv(OUTPUTS_DIR / "erreurs_validation_par_saison.csv", index=False)
    pd.DataFrame({"date_cible": val["date_target"].dt.strftime("%Y-%m-%d").to_numpy(), "reference": y_va,
                  "saison": seasons, **preds}).to_csv(OUTPUTS_DIR / "predictions_validation.csv", index=False)
    search.to_csv(OUTPUTS_DIR / "recherche_xgboost.csv", index=False)
    grid.to_csv(OUTPUTS_DIR / "grille_ridge.csv", index=False)
    importances.to_csv(OUTPUTS_DIR / "importances_xgboost.csv", index=False)
    coefs.to_csv(OUTPUTS_DIR / "coefficients_ridge.csv", index=False)

    calendar = pd.date_range("2001-01-01", "2001-12-31").append(pd.DatetimeIndex(["2000-02-29"]))
    clim_lookup = dict(zip((calendar.month * 100 + calendar.day).tolist(), clim_predict(calendar).tolist()))
    models = {"Ridge": ridge, "Forêt aléatoire": forest, "XGBoost": gbm}
    versions = {n: importlib.metadata.version(n) for n in
                ["numpy", "pandas", "scikit-learn", "xgboost", "joblib"]}
    metadata = {
        "modele": operational, "configuration": chosen[operational], "features": FEATURES, "lags": LAGS,
        "rolling_windows": ROLL_WINDOWS, "input_columns": ["DATE"] + ALL_VARS, "target": TARGET,
        "target_unit": UNIT, "horizon_days": 1, "backend": f"XGBoost {versions['xgboost']}",
        "hyperparameters": best_params, "month_season": month_season, "interval_level": INTERVAL_LEVEL,
        "interval_residual_quantiles": interval, "validation_metrics": scores[operational],
        "training_target_start": str(train["date_target"].min().date()),
        "training_target_end": str(train["date_target"].max().date()),
        "climatology_target_start": str(train_history["date_target"].min().date()),
        "climatology_target_end": str(train_history["date_target"].max().date()),
        "data_sha256": hashlib.sha256(CLEAN_PATH.read_bytes()).hexdigest(), "versions": versions,
        "seed": SEED, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario": "Rétrospectif : observations journalières complètes disponibles jusqu'à J",
    }
    bundle = {"model": models[operational], "climatology_by_month_day": clim_lookup, **metadata}
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    joblib.dump({"models": models, "chosen": chosen, "operational": operational, "features": FEATURES,
                 "climatology_by_month_day": clim_lookup, "month_season": month_season,
                 "interval_residual_quantiles": interval, "validation_scores": scores}, ALL_MODELS_PATH, compress=3)
    (OUTPUTS_DIR / "modele_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    n_logged = journal.save()
    total = time.time() - t_start
    print(f"\nTemps d'ajustement final : " + ", ".join(f"{k} {v:.1f} s" for k, v in fit_time.items()))
    print(f"Durée totale : {total / 60:.1f} min | {n_logged} lignes ajoutées à experiments.csv")
    print(f"Modèle du prototype : {BUNDLE_PATH.name} | tous les modèles : {ALL_MODELS_PATH.name}")


if __name__ == "__main__":
    main()
