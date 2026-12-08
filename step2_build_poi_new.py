#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: collapse the multi-label POI categories to ONE category token per POI.

Rules (identical for every city pair):
  1) Count the frequency of ALL category tokens (split by comma) over the POI file of the pair.
  2) Select the Top-20 most frequent category tokens.
  3) For each business keep exactly one category token:
       - if its category list intersects the Top-20, keep the token with the highest global
         frequency (tie-breaker: earlier position in the business's original list);
       - otherwise keep the first token of its original list.
  4) Write a TSV with the same columns; only 'categories' is rewritten.

Input : <in-dir>/<pair>.txt        (from step 1)
Output: <out-dir>/<pair>_new.txt   (default out-dir = in-dir)

Usage:
  python step2_build_poi_new.py
  python step2_build_poi_new.py --pair Ren_Spa Cle_Tam
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import List, Tuple

DEFAULT_PAIRS = ("Cle_Tam", "Fra_Nash", "Ren_Spa", "ST_Tam")


def parse_categories(raw: str) -> List[str]:
    raw = "" if raw is None else str(raw).strip()
    if raw == "" or raw.lower() == "none":
        return ["None"]
    parts = [p.strip() for p in raw.split(",")]
    parts = [p for p in parts if p]
    return parts if parts else ["None"]


def read_tsv_lines(path: Path) -> Tuple[List[str], List[List[str]]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not lines:
        raise RuntimeError(f"Empty file: {path}")

    header = lines[0].split("\t")
    rows: List[List[str]] = []
    for i, line in enumerate(lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != len(header):
            raise RuntimeError(f"Bad TSV at line {i}: expected {len(header)} cols, got {len(cols)}")
        rows.append(cols)
    return header, rows


def build_pair(in_dir: Path, out_dir: Path, pair: str) -> None:
    in_path = in_dir / f"{pair}.txt"
    out_path = out_dir / f"{pair}_new.txt"
    if not in_path.is_file():
        raise FileNotFoundError(f"Missing input: {in_path} (run step 1 first)")

    header, rows = read_tsv_lines(in_path)
    if "categories" not in header:
        raise RuntimeError(f"Missing 'categories' column in {in_path}")
    cat_idx = header.index("categories")

    freq = Counter()
    for cols in rows:
        for token in parse_categories(cols[cat_idx]):
            freq[token] += 1

    top20 = {token for token, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20]}

    new_lines: List[str] = ["\t".join(header)]
    for cols in rows:
        tokens = parse_categories(cols[cat_idx])
        overlap = [t for t in tokens if t in top20]
        if overlap:
            best = max(overlap, key=lambda t: (freq[t], -tokens.index(t)))
        else:
            best = tokens[0]
        new_cols = list(cols)
        new_cols[cat_idx] = best
        new_lines.append("\t".join(new_cols))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"[{pair}] Top-20 categories (token -> count):")
    for token, count in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20]:
        print(f"  {token}\t{count}")
    print(f"[{pair}] Wrote: {out_path} ({len(rows)} rows)\n")


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Collapse POI categories to a single Top-20-aware token.")
    ap.add_argument("--pair", nargs="+", default=list(DEFAULT_PAIRS), choices=list(DEFAULT_PAIRS),
                    help="City-pair stem(s). Default: all four pairs.")
    ap.add_argument("--in-dir", type=str, default=str(here / "intermediate"))
    ap.add_argument("--out-dir", type=str, default=None, help="Default: same as --in-dir.")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    for pair in args.pair:
        build_pair(in_dir, out_dir, pair)


if __name__ == "__main__":
    main()
