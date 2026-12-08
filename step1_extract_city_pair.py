#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 1: extract one city pair from the raw Yelp Open Dataset.

Inputs (from the official Yelp Open Dataset, placed in --raw-dir):
  - yelp_academic_dataset_business.json
  - yelp_academic_dataset_review.json

Outputs (per pair, written to --out-dir):
  - <stem>.txt            POI meta: business_id, city, latitude, longitude, stars, categories
  - <stem>_u_p_text.txt   check-ins: user_id, business_id, date, text

Each Yelp *review* is treated as one *check-in* event (business_id + review date).
The check-in file of the Yelp dataset (yelp_academic_dataset_checkin.json) is NOT used.

Processing rules:
  1) keep businesses located in the two cities of the pair;
  2) find cross-city users, i.e. users with at least one review in BOTH cities;
  3) write all reviews of these users on businesses of the two cities;
  4) write only the businesses that appear in the written reviews.

Usage:
  python step1_extract_city_pair.py                      # all four pairs
  python step1_extract_city_pair.py --pair Ren_Spa       # one pair
  python step1_extract_city_pair.py --raw-dir /path/to/yelp --out-dir ./intermediate
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# pair stem -> (city A, city B) as spelled in the Yelp business file
PAIR_PRESETS: dict[str, tuple[str, str]] = {
    "Cle_Tam": ("Clearwater", "Tampa"),
    "Fra_Nash": ("Franklin", "Nashville"),
    "Ren_Spa": ("Reno", "Sparks"),
    "ST_Tam": ("Saint Petersburg", "Tampa"),
}

BUSINESS_FILE = "yelp_academic_dataset_business.json"
REVIEW_FILE = "yelp_academic_dataset_review.json"


def load_business_data(business_file: Path, city1: str, city2: str) -> dict:
    """Load businesses located in the two target cities."""
    business_data = {}
    target_cities = {city1.lower(), city2.lower()}
    with open(business_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                city = record.get("city", "").strip().lower()
                if city in target_cities:
                    business_data[record["business_id"]] = {
                        "city": city,
                        "latitude": record.get("latitude"),
                        "longitude": record.get("longitude"),
                        "stars": record.get("stars"),
                        "categories": record.get("categories", ""),
                    }
            except (json.JSONDecodeError, KeyError):
                continue
    return business_data


def find_cross_city_users(business_data: dict, review_file: Path, city1: str, city2: str) -> set:
    """Users with at least one review in each of the two cities."""
    user_cities = defaultdict(set)
    with open(review_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                business_id = record.get("business_id")
                if business_id in business_data:
                    user_cities[record["user_id"]].add(business_data[business_id]["city"])
            except Exception:
                continue
    return {
        user
        for user, cities in user_cities.items()
        if city1.lower() in cities and city2.lower() in cities
    }


def filter_and_save_cross_city_reviews(
    cross_city_users: set,
    business_data: dict,
    review_file: Path,
    output_checkin: Path,
):
    """Write the reviews (= check-ins) of cross-city users on in-pair businesses."""
    record_count = 0
    business_ids_used = set()

    output_checkin.parent.mkdir(parents=True, exist_ok=True)
    with open(output_checkin, "w", encoding="utf-8") as fout:
        fout.write("user_id\tbusiness_id\tdate\ttext\n")
        with open(review_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    user_id = record["user_id"]
                    business_id = record.get("business_id")
                    if user_id in cross_city_users and business_id in business_data:
                        text = record.get("text", "").replace("\n", " ").replace("\t", " ")
                        fout.write(f"{user_id}\t{business_id}\t{record['date']}\t{text}\n")
                        record_count += 1
                        business_ids_used.add(business_id)
                except Exception:
                    continue
    return record_count, business_ids_used


def save_business_txt(business_data: dict, output_business: Path) -> None:
    output_business.parent.mkdir(parents=True, exist_ok=True)
    with open(output_business, "w", encoding="utf-8") as f:
        f.write("business_id\tcity\tlatitude\tlongitude\tstars\tcategories\n")
        for bid, info in business_data.items():
            f.write(
                f"{bid}\t{info['city']}\t{info['latitude']}\t{info['longitude']}\t"
                f"{info['stars']}\t{info['categories']}\n"
            )


def run_pair(city1: str, city2: str, stem: str, business_file: Path, review_file: Path, out_dir: Path) -> None:
    output_business = out_dir / f"{stem}.txt"
    output_checkin = out_dir / f"{stem}_u_p_text.txt"

    print(f"\n===== [{stem}] {city1} <-> {city2} =====")
    print("Loading businesses ...")
    business_data = load_business_data(business_file, city1, city2)
    print(f"Businesses in the two cities: {len(business_data)}")

    print("Finding cross-city users ...")
    cross_city_users = find_cross_city_users(business_data, review_file, city1, city2)
    print(f"Cross-city users: {len(cross_city_users)}")

    print("Writing check-ins ...")
    record_count, business_ids_used = filter_and_save_cross_city_reviews(
        cross_city_users, business_data, review_file, output_checkin
    )
    print(f"Check-in records: {record_count}")
    print(f"Businesses used: {len(business_ids_used)}")

    # keep the order of the Yelp business file so that the output is deterministic
    save_business_txt(
        {bid: info for bid, info in business_data.items() if bid in business_ids_used},
        output_business,
    )
    print(f"Wrote: {output_business}")
    print(f"Wrote: {output_checkin}")


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Extract Yelp city pairs (reviews treated as check-ins).")
    ap.add_argument(
        "--pair",
        nargs="+",
        choices=sorted(PAIR_PRESETS),
        default=list(PAIR_PRESETS),
        help="City-pair stem(s). Default: all four pairs.",
    )
    ap.add_argument("--raw-dir", type=str, default=str(here / "raw"), help="Directory with the raw Yelp JSON files.")
    ap.add_argument("--out-dir", type=str, default=str(here / "intermediate"), help="Output directory.")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    business_file = raw_dir / BUSINESS_FILE
    review_file = raw_dir / REVIEW_FILE
    for p in (business_file, review_file):
        if not p.is_file():
            raise SystemExit(f"Missing raw Yelp file: {p}")

    for stem in args.pair:
        city1, city2 = PAIR_PRESETS[stem]
        run_pair(city1, city2, stem, business_file, review_file, Path(args.out_dir))


if __name__ == "__main__":
    main()
