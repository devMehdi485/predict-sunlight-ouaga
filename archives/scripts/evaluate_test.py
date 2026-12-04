import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Chargement des trois sets figés en S2
train_df = pd.read_csv("data/train_set.csv", parse_dates=["DATE"], index_col="DATE")
val_df = pd.read_csv("data/val_set.csv", parse_dates=["DATE"], index_col="DATE")
test_df = pd.read_csv("data/test_set.csv", parse_dates=["DATE"], index_col="DATE")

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

# Concaténation train + val pour l'apprentissage final avant test
full_train = pd.concat([train_df, val_df])
full_train_fe = create_features(full_train).dropna()
test_fe = create_features(test_df).dropna()

features = [
    "lag_1", "lag_2", "lag_3", 
    "rolling_mean_3", "rolling_mean_7", 
    "day_of_year", "T2M", "RH2M", "WS2M", "PRECTOTCORR"
]

# 2. Entraînement final sur l'ensemble Train+Val
model = HistGradientBoostingRegressor(random_state=42)
model.fit(full_train_fe[features], full_train_fe[target])

# 3. Évaluation UNIQUE sur le jeu de test (qu'on touche pour la première fois)
test_fe["prediction"] = model.predict(test_fe[features])
final_mae = mean_absolute_error(test_fe[target], test_fe["prediction"])
final_rmse = np.sqrt(mean_squared_error(test_fe[target], test_fe["prediction"]))

print("=======================================================")
print("       RÉSULTATS FINAUX SUR LE JEU DE TEST (S5)        ")
print("=======================================================")
print(f"MAE  finale : {final_mae:.3f} kWh/m²/jour")
print(f"RMSE finale : {final_rmse:.3f} kWh/m²/jour")
print("=======================================================\n")