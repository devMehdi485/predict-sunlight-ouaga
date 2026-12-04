"""Chemins et constantes partagés par tous les scripts du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Données
RAW_PATH = ROOT / "data" / "raw" / "data.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "solar_daily_clean.csv"
SPLIT_PATH = ROOT / "data" / "split.csv"            # découpage figé (une ligne par situation de prévision)
EXAMPLE_PATH = ROOT / "data" / "examples" / "derniers_jours.csv"

# Sorties
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "docs" / "figures"
EXPERIMENTS_PATH = ROOT / "experiments.csv"
TEST_LOG_PATH = OUTPUTS_DIR / "journal_test.csv"
BUNDLE_PATH = MODELS_DIR / "modele_irradiation_xgboost.joblib"   # modèle du prototype
ALL_MODELS_PATH = MODELS_DIR / "tous_les_modeles.joblib"           # tous les modèles comparés

# Point étudié (Ouagadougou)
LATITUDE, LONGITUDE = 12.37, -1.52

# Reproductibilité et protocole
SEED = 42
SPLIT = (0.70, 0.15, 0.15)          # entraînement / validation / test, dans l'ordre du temps
SELECT_ON = "MAE"                   # critère de sélection sur la validation
N_ITER_GBM = 40                     # configurations XGBoost tirées au hasard
DRY_FRAC, WET_FRAC = 0.02, 0.08     # seuils de saison (fraction du cumul annuel moyen de pluie)
RAIN_DAY_MM = 1.0
INTERVAL_LEVEL = 0.80               # niveau nominal de l'intervalle de prévision

MONTHS_FR = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
SEASON_ORDER = ["sèche", "transition", "pluvieuse"]
UNIT = "kWh/m²/jour"
