"""Revue S2 : vingt situations de prévision tirées au hasard, avec leur ensemble.

Montre aussi ce qui se passe à chaque frontière entre ensembles : le même jour calendaire
peut être la CIBLE d'une ligne d'entraînement et une ENTRÉE (irradiation de J) de la
première ligne de validation. C'est une information passée, connue au moment de la
prévision : ce n'est pas une fuite. En revanche aucune date cible n'apparaît dans deux ensembles.

Usage : python -m src.show_examples [--n 20] [--seed 42]
"""
import argparse

import pandas as pd

from src.config import SEED
from src.dataset import build_table, load_daily, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    sets = load_split(build_table(load_daily()))
    full = pd.concat([d.assign(ensemble=k) for k, d in sets.items()])
    cols = ["date_J", "date_target", "ensemble", "irr_lag0", "irr_mean7", "T2M_J", "RH2M_J", "PRECTOTCORR_J", "y"]
    sample = full.sample(args.n, random_state=args.seed).sort_values("date_J")[cols]
    pd.set_option("display.width", 160)
    print(f"{args.n} situations de prévision tirées au hasard (graine {args.seed}) :")
    print(sample.round(2).to_string(index=False))

    targets = {k: set(d["date_target"]) for k, d in sets.items()}
    print("\nDates cibles communes à deux ensembles :",
          len(targets["train"] & targets["validation"]) + len(targets["validation"] & targets["test"])
          + len(targets["train"] & targets["test"]))
    for a, b in (("train", "validation"), ("validation", "test")):
        last, first = sets[a].iloc[-1], sets[b].iloc[0]
        print(f"Frontière {a} -> {b} : dernière cible {a} = {last['date_target']:%d/%m/%Y} ; "
              f"premier jour J {b} = {first['date_J']:%d/%m/%Y} (même jour : il sert d'entrée, pas de cible)")


if __name__ == "__main__":
    main()
