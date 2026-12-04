"""Prototype : prévision de l'irradiation de J+1 à Ouagadougou.

Lancement depuis la racine du projet : streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import EXAMPLE_PATH, OUTPUTS_DIR  # noqa: E402
from src.predict import load_bundle, predict  # noqa: E402

st.set_page_config(page_title="Irradiation J+1 — Ouagadougou", layout="wide")
st.title("Prévision de l'irradiation solaire du lendemain — Ouagadougou")
st.caption("Données NASA POWER (estimations satellite/modèle, maille ≈ 50 km). Outil d'aide à la décision, "
           "pas une mesure au sol.")

bundle = load_bundle()
tab1, tab2 = st.tabs(["Prévision du lendemain", "Prévision contre réalité"])

with tab1:
    up = st.file_uploader("CSV des 30 derniers jours (DATE, ALLSKY_SFC_SW_DWN, T2M, RH2M, WS2M, PRECTOTCORR)",
                          type="csv")
    source = up if up is not None else EXAMPLE_PATH
    if up is None:
        st.info(f"Exemple utilisé : {EXAMPLE_PATH.name} (2 au 31 décembre 2025).")
    try:
        date, value, low, high, season = predict(source, bundle)
    except (ValueError, KeyError) as err:
        st.error(f"Fichier refusé : {err}")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Irradiation prévue le {date:%d/%m/%Y}", f"{value:.2f} kWh/m²/jour")
    c2.metric(f"Intervalle {int(100 * bundle['interval_level'])} %", f"{low:.2f} – {high:.2f}")
    c3.metric("Saison", season)

    st.subheader("Consigne de charge pour ce soir (paramètres illustratifs)")
    a, b, c = st.columns(3)
    pv = a.number_input("Puissance crête PV (kWc)", 0.0, 1000.0, 2.0)
    perf = a.number_input("Rendement global", 0.0, 1.0, 0.75)
    batt = b.number_input("Énergie batterie disponible (kWh)", 0.0, 10000.0, 6.0)
    reserve = b.number_input("Réserve minimale (kWh)", 0.0, 10000.0, 2.0)
    prio_soir = c.number_input("Besoins prioritaires ce soir (kWh)", 0.0, 10000.0, 1.5)
    prio_dem = c.number_input("Besoins prioritaires demain (kWh)", 0.0, 10000.0, 9.5)
    flex = st.number_input("Usages flexibles demandés ce soir (kWh)", 0.0, 10000.0, 2.0)
    prudent = st.checkbox("Décider sur la borne basse de l'intervalle (prudent)", value=True)
    irr = low if prudent else value
    production = irr * pv * perf
    marge = min(batt - reserve - prio_soir, batt - reserve - prio_soir + production - prio_dem)
    autorise = min(flex, max(0.0, marge))
    niveau = ("Charges prioritaires uniquement" if autorise == 0 and flex > 0
              else "Charge réduite" if autorise < flex else "Charge normale")
    st.write(f"Production estimée demain : **{production:.2f} kWh** → **{niveau}** "
             f"({autorise:.2f} / {flex:.2f} kWh flexibles autorisés).")

with tab2:
    path = OUTPUTS_DIR / "predictions_test.csv"
    label = "test (2019-2025)"
    if not path.exists():
        path, label = OUTPUTS_DIR / "predictions_validation.csv", "validation (2013-2019)"
    pred = pd.read_csv(path, parse_dates=["date_cible"])
    model = bundle["modele"]
    last = pred[pred["date_cible"] >= pred["date_cible"].max() - pd.Timedelta(days=183)]
    st.subheader(f"Derniers six mois du jeu de {label}")
    st.line_chart(last.set_index("date_cible")[["reference", model, "Persistance"]]
                  .rename(columns={"reference": "Observée (NASA POWER)", model: f"Prévue ({model})"}))
    mae = (last["reference"] - last[model]).abs().mean()
    mae_p = (last["reference"] - last["Persistance"]).abs().mean()
    st.write(f"MAE sur la période : {model} **{mae:.3f}**, persistance {mae_p:.3f} kWh/m²/jour.")
