"""Étape 2 — Découpage chronologique figé : 70 % entraînement, 15 % validation, 15 % test.

Le fichier data/split.csv associe chaque date J à son ensemble. Une fois créé, il n'est
plus jamais réécrit : une nouvelle exécution vérifie seulement qu'il est identique
(option --force pour le régénérer volontairement).

Usage : python -m src.split
"""
import argparse

import pandas as pd

from src.config import OUTPUTS_DIR, SPLIT, SPLIT_PATH
from src.dataset import build_table, leakage_check, load_daily


def make_split(table):
    n = len(table)
    n_tr, n_va = int(round(SPLIT[0] * n)), int(round(SPLIT[1] * n))
    ensemble = ["train"] * n_tr + ["validation"] * n_va + ["test"] * (n - n_tr - n_va)
    return pd.DataFrame({"date_J": table["date_J"].dt.strftime("%Y-%m-%d").to_numpy(),
                         "date_target": table["date_target"].dt.strftime("%Y-%m-%d").to_numpy(),
                         "ensemble": ensemble})


def summary(table, split):
    rows = []
    t = table.assign(ensemble=split["ensemble"].to_numpy())
    for name in ("train", "validation", "test"):
        d = t[t["ensemble"] == name]
        rows.append({"ensemble": name, "n": len(d), "part_pct": round(100 * len(d) / len(t), 2),
                     "premier_J": d["date_J"].min().date(), "dernier_J": d["date_J"].max().date(),
                     "premiere_cible": d["date_target"].min().date(), "derniere_cible": d["date_target"].max().date(),
                     "cible_moyenne": round(d["y"].mean(), 3), "cible_ecart_type": round(d["y"].std(), 3)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="réécrire le découpage figé")
    args = parser.parse_args()

    daily = load_daily()
    print(f"Test anti-fuite réussi sur {leakage_check(daily)} dates de coupure.")
    table = build_table(daily)
    split = make_split(table)
    tr, va, te = (table[split["ensemble"].to_numpy() == s] for s in ("train", "validation", "test"))
    assert tr["date_target"].max() < va["date_target"].min() and va["date_target"].max() < te["date_target"].min()

    if SPLIT_PATH.exists() and not args.force:
        frozen = pd.read_csv(SPLIT_PATH, dtype=str)
        if not frozen.equals(split.astype(str)):
            raise SystemExit("Le découpage recalculé diffère de data/split.csv (figé). "
                             "Vérifier les données ; --force pour régénérer volontairement.")
        print("data/split.csv existe déjà et est identique au découpage recalculé (figé).")
    else:
        split.to_csv(SPLIT_PATH, index=False)
        print(f"Découpage écrit dans {SPLIT_PATH.name}.")
    OUTPUTS_DIR.mkdir(exist_ok=True)
    tab = summary(table, split)
    tab.to_csv(OUTPUTS_DIR / "decoupage.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
