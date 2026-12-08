#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Print the dataset statistics reported in the paper from the files produced by step 3:
users, source -> target direction counts, train/valid/test users (also per direction),
POIs and check-ins.

Usage:
  python dataset_stats.py                       # reads ./processed
  python dataset_stats.py --out-root /path/to/processed
"""

from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

PAIR_DIRS = {
    "Reno-Sparks": "Reno-Sparks",
    "Franklin-Nashville": "Franklin-Nashville",
    "Clearwater-Tampa": "Clearwater-Tampa",
    "Tampa-SaintPetersburg": "Tampa-SaintPetersburg",
}


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Dataset statistics of the processed city pairs.")
    ap.add_argument("--out-root", type=str, default=str(here / "processed"))
    args = ap.parse_args()
    root = Path(args.out_root)

    print("| Pair | Users | Train/Valid/Test | POIs | Source-city check-ins | Target-city check-ins |")
    print("|---|---|---|---|---|---|")
    detail = []
    for name, d in PAIR_DIRS.items():
        base = root / d
        if not (base / "travel.txt").is_file():
            print(f"| {name} | (missing: run step 3) | | | | |")
            continue
        travel = [r for r in read_tsv(base / "travel.txt") if len(r) == 3]
        home = read_tsv(base / "home.txt")
        oot = read_tsv(base / "oot.txt")
        n_poi = len(read_tsv(base / "hg.txt"))
        with (base / "data_split.pkl").open("rb") as f:
            tr, va, te = pickle.load(f)
        print(f"| {name} | {len(travel)} | {len(tr)}/{len(va)}/{len(te)} | {n_poi} | {len(home)} | {len(oot)} |")

        all_dir = Counter((r[1], r[2]) for r in travel)
        test_dir = Counter((travel[int(i)][1], travel[int(i)][2]) for i in te)
        for (src, dst), n in sorted(all_dir.items(), key=lambda kv: -kv[1]):
            detail.append((name, f"{src} -> {dst}", n, f"{100.0 * n / len(travel):.1f}%", test_dir[(src, dst)]))

    print()
    print("| Pair | Source -> Target | Users | Share | Test users |")
    print("|---|---|---|---|---|")
    for row in detail:
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
