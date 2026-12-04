# Prévision quotidienne de l'irradiation à Ouagadougou

Équipe : TIDJANI Mehdi, NIKIEMA Sirice, SEDGA Saadia — IIAA752 Projet IA, sujet 4.

Le projet compare persistance, climatologie du même jour, Ridge, régression ordinaire et XGBoost pour prévoir l'irradiation de J+1 à partir des données jusqu'à J. La cible s'exprime en kWh/m²/jour.

## Scénario et limites

L'expérience est rétrospective et suppose les observations journalières complètes de J disponibles. NASA POWER annonce 2 à 3 jours de latence météo et 5 à 7 jours de latence solaire. Une exécution sur un historique ancien prédit le jour suivant la dernière date du fichier. Elle ne constitue pas une prévision pour le lendemain de la date d'exécution.

Source officielle https://power.larc.nasa.gov/docs/faqs/data/

Pour une décision réelle le soir, il faut définir les données effectivement accessibles à cette heure et réévaluer le protocole. Le notebook contient une consigne énergétique illustrative. Ses paramètres doivent être adaptés au mini-réseau et ses bilans agrégés ne représentent pas les contraintes horaires.

## Reproduire en 6 commandes (pipeline scripté, sans notebook)

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.prepare_data      # data/raw/data.csv -> data/processed/solar_daily_clean.csv (identique à l'octet)
.venv\Scripts\python -m src.split             # découpage chronologique figé : data/split.csv (vérifie s'il existe)
.venv\Scripts\python -m src.train             # baselines + Ridge + forêt + XGBoost, sélection sur VALIDATION, journal experiments.csv (~3,5 min)
.venv\Scripts\python -m src.analyse_erreurs   # 10 plus grosses erreurs sur la validation
.venv\Scripts\python predire.py data/examples/derniers_jours.csv
.venv\Scripts\streamlit run app/app.py        # prototype
```

`python -m src.evaluate` évalue le **test une seule fois** et inscrit chaque consultation dans `outputs/journal_test.csv` (refus sans `--encore`). `python -m src.show_examples` affiche 20 situations tirées au hasard avec leur ensemble (revue S2).

Résultats de validation attendus (MAE, kWh/m²/jour) : persistance 0,853 ; climatologie 0,733 ; Ridge 0,706 ; forêt aléatoire 0,670 ; XGBoost 0,671 (gain de 21 % sur la persistance). XGBoost (approche prévue) alimente le prototype ; la forêt aléatoire est un contrôle exploratoire.

## Installation (historique, notebooks)

Python 3.13 a servi à l'exécution de référence. Depuis ce dossier, dans PowerShell ou CMD, exécuter les commandes suivantes.

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name python3
```

La commande d'enregistrement du noyau doit être exécutée depuis l'environnement destiné à l'expérience.

## Prédire depuis un CSV

```text
.venv\Scripts\python predire.py data/examples/derniers_jours.csv
```

Le CSV doit fournir DATE, ALLSKY_SFC_SW_DWN, T2M, RH2M, WS2M et PRECTOTCORR. Les 30 derniers jours doivent être consécutifs, sans doublon et sans valeur manquante ou sentinelle. DATE utilise AAAA-MM-JJ. Les unités météo sont respectivement °C, %, m/s et mm/jour.

L'exemple contient les dates du 2 au 31 décembre 2025. Sa sortie de référence est 5,587 kWh/m²/jour pour le 1er janvier 2026.

## Reproduire l'expérience

```text
.venv\Scripts\python train.py
```

Cette commande réexécute le notebook notebooks/03_1_corrige.ipynb, recherche les hyperparamètres, évalue les approches et exporte exactement l'objet XGBoost évalué. Elle actualise les sorties du notebook, le modèle joblib et les fichiers outputs. Elle nécessite data/processed/solar_daily_clean.csv et data/examples/derniers_jours.csv. Le temps dépend de la machine.

Les versions des dépendances sont fixées dans requirements.txt. Les métadonnées de l'export comprennent les paramètres, les périodes, les versions, les métriques et l'empreinte SHA-256 des données. Des performances comparables sont attendues avec ces données et versions. L'identité binaire entre machines n'est pas garantie.

## Données et découpage

data/raw/data.csv est l'export brut à conserver. Le notebook notebooks/01_data_audit_cleaning.ipynb produit data/processed/solar_daily_clean.csv. La phase 2 charge uniquement ce fichier nettoyé.

Le calendrier comprend 16 436 jours entre 1981 et 2025. Les 1 095 premières irradiations sont manquantes. La modélisation conserve 15 311 situations de prévision.

| Ensemble | Dates cibles | Effectif |
|---|---|---:|
| Bloc initial d'entraînement | 31/01/1984–04/06/2013 | 10 718 |
| Ajustement effectif | 02/01/1986–04/06/2013 | 10 016 |
| Validation | 05/06/2013–18/09/2019 | 2 297 |
| Test | 19/09/2019–31/12/2025 | 2 296 |

Les 702 lignes initiales, 337 en 1984 et 365 en 1985 selon la date d'émission, servent d'historique. Pour chaque année d'ajustement, les variables climatologiques utilisent uniquement les cibles des années antérieures. La climatologie de validation et de test utilise le bloc initial complet. Le 29 février reçoit la moyenne du 28 février et du 1er mars.

Les réglages reposent sur la MAE de validation. La validation croisée temporelle des cinq configurations XGBoost présélectionnées est un diagnostic de stabilité. Le test a été consulté pendant le développement. Son bilan et le bootstrap ne corrigent pas cette réutilisation.

## Fichiers de référence

- notebooks/01_data_audit_cleaning.ipynb pour la préparation.
- notebooks/02_analyse_scientifique.ipynb pour l'étude exploratoire.
- notebooks/03_1_corrige.ipynb pour l'expérience et le prototype.
- src/features.py pour les transformations communes.
- train.py pour reproduire l'expérience.
- predire.py pour charger et utiliser le modèle.
- models/modele_irradiation_xgboost.joblib pour l'objet évalué et ses métadonnées.
- outputs/metriques_test.csv pour les cinq approches.
- outputs/predictions_test.csv pour les prédictions datées.
- outputs/decoupage.csv pour les limites initiales des ensembles.
- outputs/modele_metadata.json pour la traçabilité.

Les anciennes versions des notebooks sont dans `archives/notebooks/`. Les anciens scripts utilisant un autre protocole sont dans `archives/scripts/`. Les sources techniques de construction de la présentation sont dans `archives/presentation_build/`. `archives/avant_finalisation/` conserve les sauvegardes précédentes. Ces fichiers ne sont pas nécessaires à la prédiction courante.

## Organisation du dossier

```text
Projet IA/
├── README.md
├── requirements.txt
├── train.py                     # Rejouer l'expérience
├── predire.py                   # Prédire depuis un CSV
├── data/
│   ├── raw/                     # Export NASA original
│   ├── processed/               # Données nettoyées
│   └── examples/                # Exemple de 30 jours pour la prédiction
├── notebooks/                  # Les trois notebooks de référence
├── src/                        # Transformations communes
├── models/                     # Modèle .joblib
├── outputs/                    # Métriques, prédictions et métadonnées
├── rendu/                      # Présentation finale
└── archives/                   # Anciennes versions et sauvegardes
```

Les notebooks peuvent être lancés depuis la racine ou depuis `notebooks/` : leur première cellule retrouve la racine. Les scripts retrouvent aussi le modèle et le notebook à partir de leur propre emplacement. Le chemin du CSV passé à `predire.py` est relatif au dossier où la commande est lancée, ou peut être absolu. `.venv/` et `__pycache__/` sont des dossiers techniques Python.

## Résultats et interprétation

XGBoost atteint environ 0,635 de MAE, 0,903 de RMSE et 0,170 de R² sur le test. Il améliore la persistance tout en laissant une variabilité quotidienne importante inexpliquée. L'avantage sur la persistance se concentre dans la saison des pluies. Les fortes surestimations lors des chutes d'irradiation restent importantes pour la décision énergétique.

Les valeurs NASA POWER représentent des estimations de maille. L'expérience ne valide pas la performance face à un pyranomètre local. Les prochains travaux peuvent étudier des prévisions météo disponibles à l'heure d'émission, des intervalles de prévision et une validation sur d'autres périodes.
