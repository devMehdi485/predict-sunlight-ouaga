# Rapport — Prévision de l'irradiation solaire du lendemain à Ouagadougou

**Équipe :** TIDJANI Mehdi, NIKIEMA Sirice, SEDGA Saadia

## 1. Besoin
Le gestionnaire d'un mini-réseau solaire règle chaque soir le niveau de charge autorisé. Le système prévoit l'irradiation de J+1 en kWh/m²/jour à partir des 30 derniers jours. L'erreur la plus coûteuse est de surestimer un jour sombre (voir la note de cadrage).

## 2. Données et biais
- **Source.** NASA POWER, 1981–2025, 16 436 jours. Irradiation CERES SYN1deg ; météo MERRA-2.
- **Nettoyage.** 1 095 jours sans irradiation (1981–1983) ; aucun doublon ni valeur hors bornes. `src/prepare_data.py` reproduit le fichier nettoyé à l'octet près.
- **Biais.** Les valeurs sont des estimations sur une maille d'environ 50 km, pas des mesures au sol. Le produit satellite a changé de source au fil du temps, ce qui peut créer des ruptures dans la série.
- **Latence.** NASA POWER publie les données avec 2 à 7 jours de retard : l'expérience est rétrospective.

## 3. Protocole
Découpage chronologique figé (`data/split.csv`) :

| Ensemble | Dates cibles | Lignes |
|---|---|---:|
| Entraînement | 1984–2013 | 10 718 |
| Validation | 2013–2019 | 2 297 |
| Test | 2019–2025 | 2 296 |

Règles appliquées :
- La climatologie est calculée sans fuite.
- Un test de corruption du futur est réussi.
- Toute la sélection se fait sur la validation.
- Graine 42.

**Déclaration.** Le test a été consulté plusieurs fois pendant le développement du notebook. Ces consultations sont inscrites dans `outputs/journal_test.csv`. Les chiffres de test sont donc un bilan sur une période réutilisée, pas une mesure vierge.

## 4. Baselines et modèles (validation, MAE / RMSE en kWh/m²/jour)

| Modèle | MAE | RMSE | Gain MAE vs persistance |
|---|---:|---:|---:|
| Persistance | 0,853 | 1,277 | 0 % |
| Climatologie (même jour) | 0,733 | 1,010 | 14,1 % |
| Ridge (≈ moindres carrés) | 0,706 | 0,973 | 17,2 % |
| Forêt aléatoire (contrôle) | 0,670 | 0,944 | 21,5 % |
| **XGBoost (retenu)** | **0,671** | 0,947 | 21,4 % |

**Ce qui n'a rien apporté.**
- Le lissage de la climatologie.
- Ridge par rapport aux moindres carrés (gain inférieur à 0,0001).
- Les configurations XGBoost profondes ou à fort taux d'apprentissage.
- La forêt aléatoire, à égalité avec XGBoost : le gain vient des arbres en général, pas spécifiquement du boosting.

Les 40 essais XGBoost et les ablations sont dans `experiments.csv`.

## 5. Résultats sur le test (19/09/2019 – 31/12/2025, 2 296 jours)

| Modèle | MAE | RMSE | Gain MAE vs persistance (IC 95 %) |
|---|---:|---:|---:|
| Persistance | 0,811 | 1,211 | — |
| Climatologie | 0,709 | 0,973 | 12,6 % [6,6 ; 18,0] |
| Ridge | 0,673 | 0,925 | 17,0 % [13,0 ; 20,9] |
| Forêt aléatoire | 0,636 | 0,905 | 21,6 % [18,5 ; 24,6] |
| **XGBoost** | **0,636** | **0,904** | **21,6 % [18,3 ; 24,9]** |

**MAE par saison pour XGBoost**, à comparer à la persistance :

| Saison | XGBoost | Persistance |
|---|---:|---:|
| Pluvieuse | 0,955 | 1,382 |
| Transition | 0,598 | 0,739 |
| Sèche | 0,413 | 0,416 |

En saison sèche, la persistance est presque aussi bonne. L'écart entre XGBoost et la forêt aléatoire n'est pas significatif : IC [−0,5 ; 0,7] %.

Voir `outputs/metriques_test.csv`, `outputs/erreurs_test_par_saison.csv`, `outputs/ic_gains_test.csv` et `outputs/intervalle_couverture_test.csv`.

## 6. Analyse d'erreurs
Les 10 plus grosses erreurs de la validation sont dans `outputs/erreurs_validation_top10.csv` et la figure `docs/figures/erreurs_top10.png`. Les grosses erreurs sont surtout des **chutes brutales** d'irradiation entre J et J+1 que le modèle n'anticipe pas : il les **surestime**. Elles tombent principalement en saison des pluies ou en transition (lignes de grains, nébulosité convective). Rien dans les variables du jour J ne les annonce. Seules des prévisions météo numériques ou des images satellite de nébulosité pourraient le faire.

## 7. Prototype
Lancement : `streamlit run app/app.py`. L'utilisateur dépose un CSV des 30 derniers jours et obtient la prévision de J+1, un intervalle à 80 % (calibré sur les résidus de validation par saison) et une consigne de charge illustrative. Un second onglet trace la prévision contre la réalité sur les six derniers mois.

## 8. Limites et conditions d'utilisation
Ne pas utiliser ce système :
- pour remplacer une mesure au sol ;
- quand les données du jour J ne sont pas encore disponibles (latence NASA) ;
- comme seule source de décision en saison des pluies, où les chutes brutales ne sont pas anticipées ;
- sur un autre site sans réentraînement.

## 9. Feuille de route
- Prévisions numériques du temps et nébulosité satellite.
- Validation sur pyranomètre.
- Horizons J+2 et J+3.
- Traduction de l'erreur en énergie non servie.

## Annexes
- **Fiche de données** : section 2 et `data/README.md`.
- **Fiche de modèle** : `outputs/modele_metadata.json`.
- **Répartition du travail** : TIDJANI Mehdi, NIKIEMA Sirice, SEDGA Saadia. Chaque membre maîtrise l'ensemble du projet ; rôles détaillés à préciser.
- **Outils d'IA utilisés** : un assistant d'IA conversationnel a servi pour la mise en scripts du pipeline, le prototype et la rédaction. Code relu par l'équipe.
