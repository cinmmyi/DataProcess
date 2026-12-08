#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 0 (optional): rank city pairs by the number of cross-city users.

A cross-city user of a city pair is a user with at least one Yelp review (= check-in) in BOTH
cities. The script prints the top-k city pairs with the most cross-city users and the number of
POIs (businesses) of each city; this is how city pairs with enough cross-city users were selected.

Inputs (in --raw-dir): yelp_academic_dataset_business.json, yelp_academic_dataset_review.json

Usage:
  python step0_city_pair_statistics.py
  python step0_city_pair_statistics.py --raw-dir /path/to/yelp --top-k 10
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

BUSINESS_FILE = "yelp_academic_dataset_business.json"
REVIEW_FILE = "yelp_academic_dataset_review.json"


def load_business_data(business_path: Path):
    """business_id -> city (lower-case) and the number of POIs per city."""
    business_to_city = {}
    city_poi_count = Counter()
    with business_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError as e:
                if line_num <= 10:
                    print(f"Warning: cannot parse line {line_num}: {e}")
                continue
            business_id = record.get("business_id")
            city = (record.get("city") or "").strip().lower()
            if business_id and city:
                business_to_city[business_id] = city
                city_poi_count[city] += 1
    print(f"Loaded {len(business_to_city)} businesses in {len(city_poi_count)} cities")
    return business_to_city, city_poi_count


def analyze_user_cities(business_to_city: dict, review_path: Path):
    """user_id -> set of cities in which the user has reviews."""
    user_cities = defaultdict(set)
    with review_path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            user_id, business_id = record.get("user_id"), record.get("business_id")
            if user_id and business_id in business_to_city:
                user_cities[user_id].add(business_to_city[business_id])
            if n % 1_000_000 == 0:
                print(f"  processed {n:,} reviews ...")
    return user_cities


def count_city_pair_users(user_cities: dict) -> Counter:
    counts = Counter()
    for cities in user_cities.values():
        if len(cities) >= 2:
            for pair in combinations(sorted(cities), 2):
                counts[pair] += 1
    return counts


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Rank Yelp city pairs by cross-city users.")
    ap.add_argument("--raw-dir", type=str, default=str(here / "raw"))
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)

    business_to_city, city_poi_count = load_business_data(raw_dir / BUSINESS_FILE)
    user_cities = analyze_user_cities(business_to_city, raw_dir / REVIEW_FILE)
    pair_counts = count_city_pair_users(user_cities)

    print(f"\nTop-{args.top_k} city pairs by number of cross-city users")
    print(f"{'Rank':<5}{'City 1':<24}{'City 2':<24}{'Cross-city users':<18}{'POIs 1':<9}{'POIs 2':<9}")
    for rank, ((c1, c2), n) in enumerate(pair_counts.most_common(args.top_k), 1):
        print(f"{rank:<5}{c1.title():<24}{c2.title():<24}{n:<18}{city_poi_count[c1]:<9}{city_poi_count[c2]:<9}")


if __name__ == "__main__":
    main()
