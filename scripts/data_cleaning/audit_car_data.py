"""Local-only audit for the four-feature Palestinian car-price CSV (Python 3.9+)."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median

CORE = ("make", "model", "model_year", "fuel_type", "asking_price_ils")
FUELS = {"petrol", "diesel", "hybrid", "plug in hybrid", "mild hybrid", "electric"}
MISSING = {"", "null", "none", "nan", "n a", "na", "unknown", "غير متوفر", "غير معروف", "غير محدد"}


def key(value):
    s = unicodedata.normalize("NFKD", value.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[\W_]+", " ", s).split())


def audit(path, output):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        expected = {*CORE, "split", "dataset_source", "source_row", "vehicle_group"}
        if not expected <= set(reader.fieldnames or []) or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise SystemExit("Wrong or malformed CSV. Use palestine_cars_model_cleaned_v2.csv.")
        rows = list(reader)
    if not rows:
        raise SystemExit("CSV is empty.")
    issues = defaultdict(list)
    data = {}
    peers, spellings, ids = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    groups = defaultdict(set)
    for i, row in enumerate(rows):
        if None in row or any(v is None for v in row.values()):
            issues[i].append("malformed_csv_row")
        for field in expected:
            row[field] = row.get(field) or ""
            if key(row[field]) in MISSING:
                issues[i].append("missing_" + field)
        mk, md, fuel = (key(row[k]) for k in ("make", "model", "fuel_type"))
        for field in ("make", "model", "fuel_type"):
            if row[field] != " ".join(row[field].split()):
                issues[i].append("whitespace_" + field)
        if fuel not in FUELS and fuel not in MISSING:
            issues[i].append("unknown_fuel_category")
        year = price = None
        try:
            value = int(row["model_year"])
            if not re.fullmatch(r"[0-9]{4}", row["model_year"]) or not 1886 <= value <= date.today().year + 1:
                raise ValueError
            year = value
        except ValueError:
            if row["model_year"].strip():
                issues[i].append("invalid_model_year")
        month = row.get("published_month") or ""
        if month and not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
            issues[i].append("invalid_publication_month")
        elif month and year and year > int(month[:4]) + 1:
            issues[i].append("model_year_after_publication")
        try:
            value = Decimal(row["asking_price_ils"])
            if not re.fullmatch(r"[0-9]+(\.[0-9]{1,2})?", row["asking_price_ils"]) or not value.is_finite() or value <= 0:
                raise ValueError
            price = value
        except (InvalidOperation, ValueError):
            if row["asking_price_ils"].strip():
                issues[i].append("invalid_asking_price")
        split, source, group = (row[k].strip() for k in ("split", "dataset_source", "vehicle_group"))
        if split not in {"train", "test"}:
            issues[i].append("invalid_split")
        if source not in {"Cars4Sale.ps", "previous_local"}:
            issues[i].append("unexpected_source")
        if split in {"train", "test"} and group:
            groups[group].add(split)
        if source and row["source_row"]:
            ids[source, row["source_row"]].append(i)
        for tag, name, token in (("make", row["make"], (mk,)), ("model", row["model"], (mk, md))):
            if token[-1] not in MISSING:
                spellings[(tag, token)][name].append(i)
        if year is not None and price is not None and mk not in MISSING and md not in MISSING and fuel in FUELS:
            data[i] = (mk, md, fuel, year, price)
            if split == "train" and not issues[i]:
                peers[mk, md, fuel].append((i, year, price, group))
    for matching in ids.values():
        if len(matching) > 1:
            for i in matching:
                issues[i].append("duplicate_source_row_identifier")
    for (tag, _), variants in spellings.items():
        if len(variants) > 1:
            for matching in variants.values():
                for i in matching:
                    issues[i].append("spelling_format_variants_" + tag)
    overlaps = {g for g, sides in groups.items() if len(sides) > 1}
    details = []
    count = Counter()
    by_split = defaultdict(Counter)
    prices_by_status = Counter()
    for i, row in enumerate(rows):
        flags = issues[i]
        group = row["vehicle_group"].strip()
        if group in overlaps:
            flags.append("group_in_train_and_test")
        n = 0
        mid = ratio = ""
        status = "invalid_or_incomplete_for_price_comparison"
        if i in data:
            mk, md, fuel, year, price = data[i]
            sample = [v for j, y, v, g in peers[mk, md, fuel]
                      if j != i and abs(y - year) <= 2 and not (group and group == g) and g not in overlaps]
            n = len(sample)
            if n >= 8:
                center = median(sample)
                factor = price / center
                mid, ratio = str(center), str(round(factor, 3))
                status = "compared_to_training_peers"
                if factor >= Decimal("2.5"):
                    flags.append("price_high_vs_similar_training_cars")
                elif factor <= Decimal("0.4"):
                    flags.append("price_low_vs_similar_training_cars")
            else:
                status = "too_few_similar_training_cars"
            if price == 1234567:
                flags.append("known_placeholder_price_pattern")
        prices_by_status[status] += 1
        count.update(set(flags))
        by_split[row["split"] if row["split"] in {"train", "test"} else "other"].update(set(flags))
        details.append({k: row[k] for k in (*CORE, "dataset_source", "source_row", "split")} |
                       {"csv_row": i + 2, "peer_count": n, "peer_median_ils": mid, "price_to_median_ratio": ratio,
                        "comparison_status": status, "flags": ";".join(sorted(set(flags)))})
    output.mkdir()
    with (output / "row_audit_PRIVATE.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows({k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v)
                          for k, v in row.items()} for row in details)
    summary = {"rows_scanned": len(rows), "rows_flagged": sum(bool(r["flags"]) for r in details),
               "flags_count": dict(sorted(count.items())), "flags_count_by_split": {k: dict(v) for k, v in by_split.items()},
               "price_comparison_coverage": dict(prices_by_status), "train_test_group_overlap": len(overlaps),
               "input_unchanged": True}
    (output / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("car_audit_results"))
    args = parser.parse_args()
    audit(args.csv, args.out)
