from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# Charger les fichiers relativement au projet, quel que soit le dossier courant.
data_dir = Path(__file__).resolve().parents[1] / "data"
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


# Garder l'historique du train pour les premières dates de validation.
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

# Prédiction & calcul de l'erreur absolue
val_fe['prediction'] = model.predict(val_fe[features])
val_fe["erreur_absolue"] = (val_fe[target] - val_fe["prediction"]).abs()

# Extraction des 10 pires erreurs
top10_erreurs = val_fe.sort_values(
    by="erreur_absolue", ascending=False
).head(10)

print("=== LES 10 PLUS GROSSES ERREURS DU MODÈLE EN VALIDATION ===\n")
cols_a_afficher = [
    target,
    "prediction",
    "erreur_absolue",
    "PRECTOTCORR",
    "RH2M",
]
print(top10_erreurs[cols_a_afficher].to_string())

# Sauvegarde pour le rapport
top10_erreurs.to_csv(data_dir / "top10_erreurs.csv")
print(
    "\n[OK] Les 10 pires erreurs ont été sauvegardées dans "
    f"'{data_dir / 'top10_erreurs.csv'}'."
)