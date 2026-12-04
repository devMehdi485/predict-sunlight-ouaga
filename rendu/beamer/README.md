# Présentation LaTeX Beamer

Depuis ce dossier, compiler deux fois :

    pdflatex -interaction=nonstopmode -halt-on-error presentation_ouagadougou.tex
    pdflatex -interaction=nonstopmode -halt-on-error presentation_ouagadougou.tex

Ou importer ce dossier complet dans Overleaf, en choisissant pdfLaTeX.

Conserver figures/ avec le fichier .tex. Les graphiques sont vectoriels.
Pour reconstruire les figures depuis la racine du projet :

    .venv\Scripts\python rendu/beamer/generer_figures.py

Les figures se fondent sur les données nettoyées et les prédictions sauvegardées du projet. La compilation LaTeX ne relance pas l'entraînement.
