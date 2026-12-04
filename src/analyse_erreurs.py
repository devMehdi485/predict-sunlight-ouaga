"""Analyse des dix plus grosses erreurs du modèle retenu, sur la VALIDATION (le test reste intact).

Pour chaque erreur : contexte météo du jour J (connu au moment de la prévision) et du jour
J+1 (inconnu du modèle, affiché seulement pour comprendre), plus une étiquette de diagnostic.

Usage : python -m src.analyse_erreurs
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.config import FIGURES_DIR, OUTPUTS_DIR, RAIN_DAY_MM  # noqa: E402
from src.dataset import load_daily  # noqa: E402
from src.predict import load_bundle  # noqa: E402

BIG_JUMP = 1.5   # kWh/m²/jour : variation jour à jour considérée comme une rupture


def diagnostic(row):
    if row["residu"] < 0 and row["variation_J_J1"] <= -BIG_JUMP:
        tag = "chute brutale non anticipée"
    elif row["residu"] > 0 and row["variation_J_J1"] >= BIG_JUMP:
        tag = "remontée brutale non anticipée"
    elif row["residu"] < 0:
        tag = "journée plus sombre que prévu"
    else:
        tag = "journée plus claire que prévu"
    if row["PRECTOTCORR_J1"] >= RAIN_DAY_MM:
        tag += " ; pluie le jour prévu"
    if row["RH2M_J1"] - row["RH2M_J"] >= 10:
        tag += " ; humidité en forte hausse"
    return tag


def main():
    bundle = load_bundle()
    model = bundle["modele"]
    daily = load_daily()
    val = pd.read_csv(OUTPUTS_DIR / "predictions_validation.csv", parse_dates=["date_cible"])
    d = val["date_cible"]
    dJ = d - pd.Timedelta(days=1)
    frame = pd.DataFrame({
        "date_cible": d.dt.strftime("%Y-%m-%d"), "saison": val["saison"], "observee": val["reference"],
        "prevue": val[model], "residu": val["reference"] - val[model], "persistance": val["Persistance"],
        "climatologie": val["Climatologie"],
        "irr_J": daily["ALLSKY_SFC_SW_DWN"].reindex(dJ).to_numpy(),
        "RH2M_J": daily["RH2M"].reindex(dJ).to_numpy(), "RH2M_J1": daily["RH2M"].reindex(d).to_numpy(),
        "PRECTOTCORR_J": daily["PRECTOTCORR"].reindex(dJ).to_numpy(),
        "PRECTOTCORR_J1": daily["PRECTOTCORR"].reindex(d).to_numpy(),
        "WS2M_J": daily["WS2M"].reindex(dJ).to_numpy(),
    })
    frame["variation_J_J1"] = frame["observee"] - frame["irr_J"]
    top = frame.reindex(frame["residu"].abs().sort_values(ascending=False).index).head(10).copy()
    top["diagnostic"] = top.apply(diagnostic, axis=1)
    top.round(3).to_csv(OUTPUTS_DIR / "erreurs_validation_top10.csv", index=False)

    ae = frame["residu"].abs()
    jump = frame["variation_J_J1"].abs()
    rho = stats.spearmanr(ae, jump)[0]
    quart = frame.groupby(pd.qcut(jump, 4), observed=True)["residu"].apply(lambda r: r.abs().mean())
    worst5 = frame[ae >= ae.quantile(0.95)]
    summary = {
        "modele": model,
        "MAE validation": ae.mean(),
        "Spearman |erreur| vs |I(J+1)-I(J)|": rho,
        "MAE quand |variation| dans le 1er quart": quart.iloc[0],
        "MAE quand |variation| dans le 4e quart": quart.iloc[-1],
        "part de surestimations parmi les 5 % pires": 100 * (worst5["residu"] < 0).mean(),
        "part des 5 % pires en saison pluvieuse ou transition": 100 * (worst5["saison"] != "sèche").mean(),
        "MAE jours de pluie (J+1)": ae[frame["PRECTOTCORR_J1"] >= RAIN_DAY_MM].mean(),
        "MAE jours sans pluie (J+1)": ae[frame["PRECTOTCORR_J1"] < RAIN_DAY_MM].mean(),
    }
    pd.Series(summary).to_csv(OUTPUTS_DIR / "erreurs_validation_resume.csv", header=["valeur"])

    # Figure : 10 fenêtres de ±10 jours autour de chaque erreur
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.2), sharey=True)
    pred_series = pd.Series(val[model].to_numpy(), index=d)
    for ax, (_, r) in zip(axes.ravel(), top.iterrows()):
        c = pd.Timestamp(r["date_cible"])
        win = pd.date_range(c - pd.Timedelta(days=10), c + pd.Timedelta(days=10))
        ax.plot(win, daily["ALLSKY_SFC_SW_DWN"].reindex(win), color="black", lw=1.4, label="observée")
        ax.plot(win, pred_series.reindex(win), color="tab:red", lw=1.2, label=f"prévue ({model})")
        ax.axvline(c, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{c:%d/%m/%Y} ({r['saison']})\nrésidu {r['residu']:+.2f}", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
    axes[0, 0].set_ylabel("kWh/m²/jour")
    axes[1, 0].set_ylabel("kWh/m²/jour")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Dix plus grosses erreurs sur la validation (2013-2019)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "erreurs_top10.png", dpi=130)

    pd.set_option("display.width", 200)
    cols = ["date_cible", "saison", "observee", "prevue", "residu", "irr_J", "variation_J_J1", "RH2M_J", "RH2M_J1",
            "PRECTOTCORR_J", "PRECTOTCORR_J1", "diagnostic"]
    print(top[cols].round(2).to_string(index=False))
    print()
    for k, v in summary.items():
        print(f"{k:55s}: {v:.3f}" if isinstance(v, float) else f"{k:55s}: {v}")


if __name__ == "__main__":
    main()
