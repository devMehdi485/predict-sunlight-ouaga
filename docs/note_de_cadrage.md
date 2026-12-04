# Note de cadrage — Prévoir l'ensoleillement du lendemain à Ouagadougou (sujet 4)

**Équipe :** TIDJANI Mehdi, NIKIEMA Sirice, SEDGA Saadia

**Contexte et utilisateur.** Le gestionnaire d'un mini-réseau solaire avec batteries règle chaque soir le niveau de charge autorisé. S'il sait que demain sera voilé, il limite ce soir les usages flexibles pour préserver la batterie ; si demain est clair, il les autorise.

**Problématique.** Entrée : les 30 derniers jours observés jusqu'au jour J (irradiation ALLSKY_SFC_SW_DWN, T2M, RH2M, WS2M, PRECTOTCORR). Sortie : irradiation quotidienne de J+1 en kWh/m²/jour. Tâche : régression sur série temporelle, horizon 1 jour.

**Données.** NASA POWER (CC BY 4.0), point 12,37 N / −1,52, 1981–2025, un point par jour (16 436 jours). Irradiation absente de 1981 à 1983 (codes −999). Ce sont des estimations satellite/réanalyse sur une maille d'environ 50 km, pas des mesures au sol.

**Métriques.** MAE (métrique principale, lisible en kWh/m²/jour et proportionnelle à l'énergie mal anticipée) et RMSE (pénalise les grosses erreurs, les plus coûteuses pour la batterie). On ajoute le gain relatif sur la persistance et l'erreur par saison (sèche, transition, pluvieuse). L'erreur la plus coûteuse est la **surestimation** d'un jour sombre : on autorise trop de consommation et la batterie descend sous la réserve.

**Critère de succès et baselines.** Battre la persistance (demain = aujourd'hui) **et** la climatologie (moyenne du même jour de l'année sur l'entraînement), en MAE et en RMSE, sur la validation puis sur le test, et sur chaque saison. L'objectif chiffré est un gain de MAE d'au moins 10 % sur la persistance.

**Protocole.** Découpage chronologique 70/15/15, figé dans `data/split.csv` : entraînement 1984–2013, validation 2013–2019, test 2019–2025. Un découpage aléatoire mettrait des jours voisins, très corrélés, des deux côtés et gonflerait les scores. Tous les réglages se font sur la validation. Les statistiques apprises (standardisation, climatologie) viennent de l'entraînement seul. Un test automatique vérifie l'absence de fuite. Le test n'est évalué qu'une fois, et chaque consultation est journalisée. Graine 42 ; versions dans `requirements.txt`.

**Modèles prévus.** Un modèle linéaire (Ridge) sur des variables construites : retards, moyennes glissantes, jour de l'année en sinus/cosinus, climatologie. Puis un gradient boosting (XGBoost, recherche aléatoire de 40 configurations).

**Risques et parades.**
- Fuite temporelle : découpage chronologique et test de corruption du futur.
- Données de maille et non au sol : limite déclarée, et validation sur pyranomètre en perspective.
- Deux régimes climatiques : erreur rapportée par saison.
- Latence de NASA POWER (2 à 7 jours) : scénario rétrospectif déclaré.
- Test regardé trop souvent : journal des consultations.

**Hors périmètre.** Production photovoltaïque réelle, prévision intrajournalière, prévisions météo numériques, autres sites.

**Planning et répartition.** Voir la section dédiée du rapport (S1 cadrage, S2 données et découpage, S3 baselines, S4 modèles, erreurs et prototype, S5 gel et test, S6 soutenance). Équipe : TIDJANI Mehdi, NIKIEMA Sirice, SEDGA Saadia.
