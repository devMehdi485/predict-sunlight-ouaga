"""Raccourci : python predire.py data/examples/derniers_jours.csv (équivaut à python -m src.predict ...)."""
from src.predict import main, predict  # noqa: F401  (predict reste importable depuis predire)

if __name__ == "__main__":
    main()
