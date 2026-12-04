from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

data_dir = Path(__file__).resolve().parents[1] / "data"

# Charger les jeux de données quel que soit le dossier courant.
train_df = pd.read_csv(
    data_dir / "train_set.csv", parse_dates=["DATE"], index_col="DATE"
)
val_df = pd.read_csv(
    data_dir / "val_set.csv", parse_dates=["DATE"], index_col="DATE"
)

target = "ALLSKY_SFC_SW_DWN"


def create_features(df):
    df = df.copy()
    df["lag_1"] = df[target].shift(1)
    df["lag_2"] = df[target].shift(2)
    df["lag_3"] = df[target].shift(3)
    df["rolling_mean_3"] = df[target].shift(1).rolling(window=3).mean()
    df["rolling_mean_7"] = df[target].shift(1).rolling(window=7).mean()
    df["day_of_year"] = df.index.day_of_year
    return df


# Conserver l'historique du train pour les lags au début de la validation.
combined_df = pd.concat([train_df, val_df])
combined_fe = create_features(combined_df)
train_fe = combined_fe.loc[train_df.index].dropna()
val_fe = combined_fe.loc[val_df.index].dropna()

features = [
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_mean_7",
    "day_of_year",
    "T2M",
    "RH2M",
    "WS2M",
    "PRECTOTCORR",
]

# Entraînement
model = HistGradientBoostingRegressor(random_state=42)
model.fit(train_fe[features], train_fe[target])

# Prédictions sur la validation
val_fe["prediction"] = model.predict(val_fe[features])
val_fe["erreur_absolue"] = (val_fe[target] - val_fe["prediction"]).abs()


# 2. Définition simple des saisons (Ex: Saison des pluies = Mois 6, 7, 8, 9 ; Saison sèche = Reste)
def get_saison(mois):
    if mois in [6, 7, 8, 9]:
        return "Saison des pluies (Hivernage)"
    else:
        return "Saison sèche / Harmattan"


val_fe["saison"] = val_fe.index.month.map(get_saison)

# 3. Évaluation par saison
print("=== ANALISE DES ERREURS PAR SAISON (MAE) ===")
for saison, group in val_fe.groupby("saison"):
    mae_saison = mean_absolute_error(group[target], group["prediction"])
    print(
        f"- {saison} : MAE = {mae_saison:.3f} kWh/m²/jour "
        f"(sur {len(group)} jours)"
    )