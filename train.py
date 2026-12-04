"""Raccourci : enchaîne nettoyage, découpage figé et entraînement (validation uniquement)."""
import subprocess
import sys

for step in ("src.prepare_data", "src.split", "src.train"):
    print(f"\n=== python -m {step}")
    subprocess.run([sys.executable, "-m", step], check=True)
