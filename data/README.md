# Données

- Source : NASA POWER, données quotidiennes, licence CC BY 4.0, https://power.larc.nasa.gov/api/temporal/daily/point
- Requête : `parameters=ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,PRECTOTCORR&community=RE&latitude=12.37&longitude=-1.52&start=19810101&end=20251231&format=CSV`
- Version utilisée : `raw/data.csv` (export du 2 novembre 2025, 660 Ko, versionné car léger), SHA-256 `d5b920e066f22a19166dc02c30c178cc29a316fe3ae9e3d77f1a230a461b04a2`
- `processed/` est régénéré par `python -m src.prepare_data` (SHA-256 attendu `4c22a29c61a073e95a41fe5a042811c9c25ad329a6d91748bb651ed6237d266b`).
- `split.csv` : découpage figé train / validation / test (une ligne par date J).
- `examples/derniers_jours.csv` : 30 jours (2 au 31/12/2025) pour tester la prédiction.

**Ce que les données ne couvrent pas.**
- Ce ne sont pas des mesures au sol : ce sont des estimations satellite et de réanalyse sur une maille d'environ 50 km.
- L'irradiation manque avant 1984.
- Elles ne contiennent ni nébulosité, ni aérosols, ni prévisions météo.
- Elles sont publiées avec 2 à 7 jours de retard.
