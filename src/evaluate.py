"""Étape 4 — Évaluation finale sur le jeu de TEST (à n'exécuter qu'une fois, modèles figés).

Chaque exécution est inscrite dans outputs/journal_test.csv, ce qui permet de répondre
honnêtement à la question « combien de fois avez-vous regardé le test ? ». Si le journal
contient déjà une évaluation, le script refuse de tourner sans --encore.

Usage : python -m src.evaluate
"""
import argparse
import csv
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from src.config import ALL_MODELS_PATH, MONTHS_FR, OUTPUTS_DIR, TEST_LOG_PATH
from src.dataset import FEATURES, build_table, load_daily, load_split
from src.features import METEO, with_climatology
from src.models import Journal, block_bootstrap_gain, metrics

ORDER = ["Persistance", "Climatologie", "Ridge", "Forêt aléatoire", "XGBoost"]


def log_test_run(journal, operational, val_mae, test_mae, note):
    new = not TEST_LOG_PATH.exists()
    with TEST_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "auteur", "commit", "outil", "modele", "mae_validation", "mae_test", "note"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), journal.author, journal.commit, "src.evaluate",
                    operational, f"{val_mae:.4f}", f"{test_mae:.4f}", note])


def previous_runs():
    if not TEST_LOG_PATH.exists():
        return pd.DataFrame()
    log = pd.read_csv(TEST_LOG_PATH)
    return log[log["outil"] == "src.evaluate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encore", action="store_true",
                        help="autoriser une nouvelle consultation du test (elle sera inscrite au journal)")
    parser.add_argument("--note", default="évaluation finale, modèles figés", help="motif inscrit au journal")
    args = parser.parse_args()
    runs = previous_runs()
    if len(runs) and not args.encore:
        raise SystemExit(f"Le test a déjà été évalué {len(runs)} fois par src.evaluate "
                         f"(voir {TEST_LOG_PATH.name}). Relancer avec --encore pour une nouvelle consultation déclarée.")

    pack = joblib.load(ALL_MODELS_PATH)
    lookup, month_season = pack["climatology_by_month_day"], pack["month_season"]

    def clim(dates):
        dates = pd.DatetimeIndex(dates)
        return (dates.month * 100 + dates.day).map(lookup).to_numpy(dtype=float)

    daily = load_daily()
    test = with_climatology(load_split(build_table(daily))["test"], clim)
    y = test["y"].to_numpy()
    dates = pd.DatetimeIndex(test["date_target"])
    seasons = dates.month.map(month_season).to_numpy()

    preds = {"Persistance": test["irr_lag0"].to_numpy(), "Climatologie": clim(dates)}
    for name, model in pack["models"].items():
        preds[name] = model.predict(test[FEATURES])
    operational = pack["operational"]

    # ---------------------------------------------------------------- tableau principal
    table = pd.DataFrame({m: metrics(y, preds[m]) for m in ORDER}).T
    table["gain_MAE_vs_persistance_pct"] = 100 * (1 - table["MAE"] / table.loc["Persistance", "MAE"])
    table["gain_RMSE_vs_persistance_pct"] = 100 * (1 - table["RMSE"] / table.loc["Persistance", "RMSE"])
    table["gain_MAE_vs_climatologie_pct"] = 100 * (1 - table["MAE"] / table.loc["Climatologie", "MAE"])
    table["MAE_validation"] = [pack["validation_scores"][m]["MAE"] for m in ORDER]

    ci = []
    for model, ref in [("Climatologie", "Persistance"), ("Ridge", "Persistance"), ("XGBoost", "Persistance"),
                       ("Forêt aléatoire", "Persistance"), ("Ridge", "Climatologie"), ("XGBoost", "Climatologie"),
                       ("XGBoost", "Ridge"), ("XGBoost", "Forêt aléatoire")]:
        g, lo, hi = block_bootstrap_gain(y, preds[ref], preds[model])
        ci.append({"modele": model, "reference": ref, "gain_MAE_pct": g, "IC95_bas": lo, "IC95_haut": hi,
                   "IC_exclut_0": bool(lo > 0 or hi < 0)})
    ci = pd.DataFrame(ci)

    # ---------------------------------------------------------------- par saison et par mois
    rows = []
    for season in ("sèche", "transition", "pluvieuse"):
        mask = seasons == season
        for m in ORDER:
            s = metrics(y[mask], preds[m][mask])
            rows.append({"saison": season, "modele": m, "n": int(mask.sum()), "MAE": s["MAE"], "RMSE": s["RMSE"],
                         "irradiation_moyenne": float(y[mask].mean())})
    by_season = pd.DataFrame(rows)
    pers = by_season[by_season["modele"] == "Persistance"].set_index("saison")["MAE"]
    by_season["gain_MAE_vs_persistance_pct"] = 100 * (1 - by_season["MAE"] / by_season["saison"].map(pers))
    by_month = pd.DataFrame({m: pd.Series(np.abs(y - preds[m])).groupby(dates.month).mean().to_numpy()
                             for m in ORDER}, index=MONTHS_FR)

    # ---------------------------------------------------------------- intervalle de prévision
    q = pack["interval_residual_quantiles"]
    lo = preds[operational] + np.array([q[s][0] for s in seasons])
    hi = preds[operational] + np.array([q[s][1] for s in seasons])
    inside = (y >= lo) & (y <= hi)
    cover = pd.DataFrame([{"saison": s, "n": int((seasons == s).sum()),
                           "couverture_pct": 100 * inside[seasons == s].mean(),
                           "largeur_moyenne": float((hi - lo)[seasons == s].mean())} for s in ("sèche", "transition", "pluvieuse")]
                         + [{"saison": "toutes", "n": len(y), "couverture_pct": 100 * inside.mean(),
                             "largeur_moyenne": float((hi - lo).mean())}])

    # ---------------------------------------------------------------- 10 plus grosses erreurs (descriptif)
    resid = y - preds[operational]
    big = pd.DataFrame({"date_cible": dates.strftime("%Y-%m-%d"), "saison": seasons, "observee": y,
                        "prevue": preds[operational], "residu": resid, "persistance": preds["Persistance"],
                        "climatologie": preds["Climatologie"], "variation_J_J1": y - test["irr_lag0"].to_numpy(),
                        **{f"{v}_J": test[f"{v}_J"].to_numpy() for v in METEO},
                        "PRECTOTCORR_J1": daily["PRECTOTCORR"].reindex(dates).to_numpy()})
    top10 = big.reindex(big["residu"].abs().sort_values(ascending=False).index).head(10)

    # ---------------------------------------------------------------- export
    table.to_csv(OUTPUTS_DIR / "metriques_test.csv", index_label="modele")
    ci.to_csv(OUTPUTS_DIR / "ic_gains_test.csv", index=False)
    by_season.to_csv(OUTPUTS_DIR / "erreurs_test_par_saison.csv", index=False)
    by_month.to_csv(OUTPUTS_DIR / "erreurs_test_par_mois.csv", index_label="mois")
    cover.to_csv(OUTPUTS_DIR / "intervalle_couverture_test.csv", index=False)
    top10.to_csv(OUTPUTS_DIR / "erreurs_test_top10.csv", index=False)
    pd.DataFrame({"date_cible": dates.strftime("%Y-%m-%d"), "reference": y, "saison": seasons,
                  **preds, "borne_basse": lo, "borne_haute": hi}).to_csv(OUTPUTS_DIR / "predictions_test.csv",
                                                                         index=False)
    log_test_run(Journal(enabled=False), operational, pack["validation_scores"][operational]["MAE"],
                 table.loc[operational, "MAE"], args.note)

    pd.set_option("display.width", 160)
    print("TEST (", dates.min().date(), "->", dates.max().date(), ",", len(y), "jours )")
    print(table[["MAE", "RMSE", "R2", "biais", "gain_MAE_vs_persistance_pct", "MAE_validation"]].round(3).to_string())
    print("\nGains de MAE avec IC 95 % (bootstrap par blocs de 30 jours) :")
    print(ci.round(2).to_string(index=False))
    print("\nMAE par saison :")
    print(by_season.pivot(index="modele", columns="saison", values="MAE").reindex(ORDER).round(3).to_string())
    print("\nCouverture de l'intervalle à 80 % :")
    print(cover.round(2).to_string(index=False))
    print(f"\nConsultation inscrite dans {TEST_LOG_PATH.name}.")


if __name__ == "__main__":
    main()
