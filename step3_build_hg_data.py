from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import BallTree


@dataclass(frozen=True)
class PairConfig:
    stem: str
    city_a: str  # lowercase city key as in *_new.txt; ties (equal check-ins) go to city_a as source
    city_b: str
    label_a: str  # display label written into travel/home/oot
    label_b: str
    out_dir: str  # sub-directory name under --out-root

    @property
    def cities(self) -> tuple[str, str]:
        return (self.city_a, self.city_b)


PAIR_CONFIGS: dict[str, PairConfig] = {
    "Cle_Tam": PairConfig("Cle_Tam", "clearwater", "tampa", "Clearwater", "Tampa", "Clearwater-Tampa"),
    "Fra_Nash": PairConfig("Fra_Nash", "franklin", "nashville", "Franklin", "Nashville", "Franklin-Nashville"),
    "Ren_Spa": PairConfig("Ren_Spa", "reno", "sparks", "Reno", "Sparks", "Reno-Sparks"),
    "ST_Tam": PairConfig("ST_Tam", "tampa", "saint petersburg", "Tampa", "Saint Petersburg", "Tampa-SaintPetersburg"),
}


def parse_timestamp(date_str: str) -> int:
    try:
        return int(datetime.strptime(date_str.strip(), "%Y-%m-%d %H:%M:%S").timestamp())
    except Exception:
        try:
            return int(datetime.strptime(date_str.strip(), "%Y-%m-%d").timestamp())
        except Exception:
            return 0


def load_poi_meta(poi_file: Path):
    df = pd.read_csv(poi_file, sep="\t")
    poi_city, poi_cat, poi_latlon = {}, {}, {}
    for _, row in df.iterrows():
        bid = str(row["business_id"]).strip()
        city = str(row["city"]).strip().lower()
        try:
            poi_latlon[bid] = (float(row["latitude"]), float(row["longitude"]))
        except Exception:
            pass
        cat = str(row["categories"]).strip()
        if cat == "" or cat.lower() == "none":
            cat = "None"
        poi_city[bid] = city
        poi_cat[bid] = cat
    return poi_city, poi_cat, poi_latlon


def build_pp_adj_by_distance(poi_to_idx, poi_latlon, dist_km=3.0):
    """Symmetric POI-POI adjacency: two POIs are neighbours if their distance <= dist_km."""
    n_poi = len(poi_to_idx) + 1
    pairs = {(0, 0)}
    pid_list, latlons = [], []
    for bid, pid in poi_to_idx.items():
        if bid in poi_latlon:
            pid_list.append(pid)
            latlons.append(poi_latlon[bid])
    pid_list = np.array(pid_list, dtype=np.int64)
    latlons = np.array(latlons, dtype=np.float64)
    if len(pid_list) == 0:
        row, col = zip(*pairs)
        return sp.coo_matrix(([1.0] * len(row), (list(row), list(col))), shape=(n_poi, n_poi))

    coords = np.radians(latlons)
    tree = BallTree(coords, metric="haversine")
    radius = dist_km / 6371.0088
    ind_arr = tree.query_radius(coords, r=radius, return_distance=False)

    for i in range(len(pid_list)):
        src_pid = int(pid_list[i])
        for j in ind_arr[i]:
            dst_pid = int(pid_list[int(j)])
            pairs.add((src_pid, dst_pid))
            pairs.add((dst_pid, src_pid))
    row, col = zip(*pairs)
    return sp.coo_matrix(([1.0] * len(row), (list(row), list(col))), shape=(n_poi, n_poi))


def load_checkins(checkin_file: Path, poi_city: dict, poi_cat: dict):
    checkins = []
    with checkin_file.open("r", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            parts = line.split("\t", 3)
            if len(parts) < 3:
                continue
            uid, bid, dts = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if uid == "" or bid == "" or dts == "":
                continue
            if bid not in poi_city:
                continue
            ts = parse_timestamp(dts)
            if ts <= 0:
                continue
            checkins.append(
                {"uid_raw": uid, "bid": bid, "timestamp": ts, "city": poi_city[bid], "category": poi_cat[bid]}
            )
    return checkins


def identify_travelers(checkins, pair: PairConfig):
    user_cities = defaultdict(set)
    for c in checkins:
        user_cities[c["uid_raw"]].add(c["city"])
    a, b = pair.cities
    return {u for u, cs in user_cities.items() if a in cs and b in cs}


def determine_home_region(user_checks, pair: PairConfig):
    """Source = city with more check-ins; tie -> city_a. Returns display labels (source, target)."""
    a_count = sum(1 for c in user_checks if c["city"] == pair.city_a)
    b_count = sum(1 for c in user_checks if c["city"] == pair.city_b)
    if a_count >= b_count:
        return pair.label_a, pair.label_b
    return pair.label_b, pair.label_a


def build_travel_home_oot(checkins, travelers, poi_latlon: dict, pair: PairConfig, min_checkins_per_city=5):
    user_checks = defaultdict(list)
    for c in checkins:
        if c["uid_raw"] in travelers:
            user_checks[c["uid_raw"]].append(c)
    for u in user_checks:
        user_checks[u].sort(key=lambda x: x["timestamp"])

    kept_users = []
    for u in sorted(travelers):
        if u not in user_checks:
            continue
        checks = user_checks[u]
        if len(checks) < 2:
            continue
        ori, dst = determine_home_region(checks, pair)
        c_ori = sum(1 for c in checks if c["city"] == ori.lower())
        c_dst = sum(1 for c in checks if c["city"] == dst.lower())
        if c_ori >= min_checkins_per_city and c_dst >= min_checkins_per_city:
            kept_users.append(u)

    travel_records, home_rows, oot_rows = [], [], []
    new_uid = 0
    for u in sorted(kept_users):
        checks = sorted(user_checks[u], key=lambda x: x["timestamp"])
        ori, dst = determine_home_region(checks, pair)
        travel_records.append((new_uid, ori, dst))
        for c in checks:
            bid = c["bid"]
            lat, lon = poi_latlon.get(bid, (0.0, 0.0))
            city_label = ori if c["city"] == ori.lower() else dst
            row = (new_uid, city_label, bid, c["timestamp"], c["category"], lon, lat)
            if c["city"] == ori.lower():
                home_rows.append(row)
            elif c["city"] == dst.lower():
                oot_rows.append(row)
        new_uid += 1

    home_rows.sort(key=lambda x: (x[0], x[3]))
    oot_rows.sort(key=lambda x: (x[0], x[3]))
    return travel_records, home_rows, oot_rows


def build_poi_index(home_rows, oot_rows):
    """POI index 1..n in order of first appearance (home rows, then oot rows); 0 is padding."""
    poi_to_idx = {}
    for row in list(home_rows) + list(oot_rows):
        bid = row[2]
        if bid not in poi_to_idx:
            poi_to_idx[bid] = len(poi_to_idx) + 1
    return poi_to_idx


def compute_poi_city_id(travel_records, home_rows, oot_rows, poi_to_idx):
    """City id of a POI: majority over the visiting users' region ids (equals the POI's own city)."""
    region_idx: dict[str, int] = {}
    trans: list[tuple[int, int]] = []
    for _uid, ori, dst in travel_records:
        if ori not in region_idx:
            region_idx[ori] = len(region_idx)
        if dst not in region_idx:
            region_idx[dst] = len(region_idx)
        trans.append((region_idx[ori], region_idx[dst]))
    votes: dict[int, list[int]] = defaultdict(list)
    for row in home_rows:
        votes[poi_to_idx[row[2]]].append(trans[int(row[0])][0])
    for row in oot_rows:
        votes[poi_to_idx[row[2]]].append(trans[int(row[0])][1])
    return {pid: Counter(v).most_common(1)[0][0] for pid, v in votes.items()}


def build_hg_rows(poi_to_idx, poi_cat, poi_latlon, poi_city_id):
    """hg.txt rows: poi_id, category_id, city_id, lon, lat (POI-level information only)."""
    cat_to_idx = {c: i for i, c in enumerate(sorted({poi_cat[bid] for bid in poi_to_idx}))}
    rows = []
    for bid, pid in poi_to_idx.items():
        lat, lon = poi_latlon.get(bid, (0.0, 0.0))
        rows.append((pid, cat_to_idx[poi_cat[bid]], poi_city_id.get(pid, 0), lon, lat))
    return rows


def build_split(travel_records, seed=42):
    """80/10/10 user split, performed separately inside each (source, target) direction."""
    by_direction = defaultdict(list)
    for idx, r in enumerate(travel_records):
        by_direction[(r[1], r[2])].append(idx)
    rng = np.random.RandomState(seed)
    train_idx, valid_idx, test_idx = [], [], []
    for _, idxs in by_direction.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        a, b = int(n * 0.8), int(n * 0.9)
        train_idx.extend(idxs[:a])
        valid_idx.extend(idxs[a:b])
        test_idx.extend(idxs[b:])
    return [np.array(train_idx), np.array(valid_idx), np.array(test_idx)]


def write_rows(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")


def build_from_checkins(pair: PairConfig, data_dir: Path, out_dir: Path,
                        min_checkins_per_city: int = 5, dist_km: float = 3.0, seed: int = 42) -> None:
    poi_file = data_dir / f"{pair.stem}_new.txt"
    checkin_file = data_dir / f"{pair.stem}_u_p_text.txt"
    if not poi_file.is_file():
        raise SystemExit(f"Missing POI meta: {poi_file} (run steps 1 and 2 first)")
    if not checkin_file.is_file():
        raise SystemExit(f"Missing check-ins: {checkin_file} (run step 1 first)")

    out_dir.mkdir(parents=True, exist_ok=True)

    poi_city, poi_cat, poi_latlon = load_poi_meta(poi_file)
    checkins = load_checkins(checkin_file, poi_city, poi_cat)
    travelers = identify_travelers(checkins, pair)
    travel_records, home_rows, oot_rows = build_travel_home_oot(
        checkins, travelers, poi_latlon, pair, min_checkins_per_city=min_checkins_per_city
    )

    poi_to_idx = build_poi_index(home_rows, oot_rows)
    poi_city_id = compute_poi_city_id(travel_records, home_rows, oot_rows, poi_to_idx)
    hg_rows = build_hg_rows(poi_to_idx, poi_cat, poi_latlon, poi_city_id)
    pp_adj = build_pp_adj_by_distance(poi_to_idx, poi_latlon, dist_km=dist_km)
    split_data = build_split(travel_records, seed=seed)

    write_rows(out_dir / "travel.txt", travel_records)
    write_rows(out_dir / "home.txt", home_rows)
    write_rows(out_dir / "oot.txt", oot_rows)
    write_rows(out_dir / "hg.txt", hg_rows)
    sp.save_npz(str(out_dir / "pp_adj.npz"), pp_adj)
    with (out_dir / "data_split.pkl").open("wb") as f:
        pickle.dump(split_data, f)

    tr, va, te = split_data
    print(
        f"[{pair.stem}] wrote {out_dir} | users={len(travel_records)}, POIs={len(poi_to_idx)}, "
        f"split(train/valid/test)={len(tr)}/{len(va)}/{len(te)}"
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build model-ready files for the Yelp city pairs.")
    ap.add_argument("--pair", nargs="+", default=list(PAIR_CONFIGS), choices=list(PAIR_CONFIGS),
                    help="City-pair stem(s). Default: all four pairs.")
    ap.add_argument("--data-dir", type=str, default=str(here / "intermediate"),
                    help="Directory with <stem>_new.txt and <stem>_u_p_text.txt.")
    ap.add_argument("--out-root", type=str, default=str(here / "processed"),
                    help="Output root; each pair is written to <out-root>/<pair-dir>/.")
    ap.add_argument("--min-checkins", type=int, default=5, help="Min check-ins in both source and target city.")
    ap.add_argument("--dist-km", type=float, default=3.0, help="Distance threshold of the POI-POI adjacency.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed of the user split.")
    args = ap.parse_args()

    for stem in args.pair:
        pair = PAIR_CONFIGS[stem]
        build_from_checkins(
            pair,
            data_dir=Path(args.data_dir),
            out_dir=Path(args.out_root) / pair.out_dir,
            min_checkins_per_city=args.min_checkins,
            dist_km=args.dist_km,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
