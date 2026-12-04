import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# 1. Chargement et entraînement rapide du modèle
train_df = pd.read_csv(
    "data/train_set.csv", parse_dates=["DATE"], index_col="DATE"
)
val_df = pd.read_csv("data/val_set.csv", parse_dates=["DATE"], index_col="DATE")
target = "ALLSKY_SFC_SW_DWN"


def create_features(df):
  df = df.copy()
  df["lag_1"] = df[target].shift(1)
  df["lag_2"] = df[target].shift(2)
  df["lag_3"] = df[target].shift(3)
  df["rolling_mean_3"] = df[target].shift(1).rolling(window=3).mean()
  df["rolling_mean_7"] = df[target].shift(1).rolling(window=7).mean()
  df["day_of_year"] = df.index.dayofyear
  return df


# Entraînement sur tout l'historique disponible (Train + Val) pour la prédiction
full_history = pd.concat([train_df, val_df])
full_fe = create_features(full_history).dropna()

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

model = HistGradientBoostingRegressor(random_state=42)
model.fit(full_fe[features], full_fe[target])

# 2. Récupération du dernier exemple connu dans le jeu de données pour tester
dernier_exemple = full_fe.tail(1)
date_exemple = dernier_exemple.index[0].strftime("%Y-%m-%d")

# Exécution de la prédiction
pred = model.predict(dernier_exemple[features])[0]
val_relle = dernier_exemple[target].values[0]

print("\n=======================================================")
print("   SISTÈME DE PRÉVISION DE L'IRRADIATION - OUAGADOUGOU  ")
print("=======================================================")
print(f"Exemple testé sur la date du : {date_exemple}")
print(f"- Température (T2M)         : {dernier_exemple['T2M'].values[0]} °C")
print(f"- Humidité (RH2M)           : {dernier_exemple['RH2M'].values[0]} %")
print(
    f"- Précipitations (PRECTOT)  :"
    f" {dernier_exemple['PRECTOTCORR'].values[0]} mm"
)
print("-------------------------------------------------------")
print(f"==> PRÉDICTION DU LENDEMAINS : {pred:.3f} kWh/m²/jour")
print(f"    (Valeur réelle archivée  : {val_relle:.3f} kWh/m²/jour)")
print("=======================================================\n")