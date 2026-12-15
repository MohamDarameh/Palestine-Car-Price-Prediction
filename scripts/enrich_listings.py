import argparse
from pathlib import Path

import pandas as pd


FUEL_GROUP = {
    "petrol": "combustion",
    "diesel": "combustion",
    "hybrid": "hybrid",
    "mild_hybrid": "hybrid",
    "plug_in_hybrid": "hybrid",
    "electric": "electric",
}


def enrich(cars):
    listing_year = pd.to_datetime(cars["listing_date"], format="ISO8601", errors="coerce").dt.year
    published_year = pd.to_datetime(cars["published_month"], format="%Y-%m", errors="coerce").dt.year
    model_year = pd.to_numeric(cars["model_year"], errors="coerce")
    age = listing_year.fillna(published_year) - model_year
    return cars.assign(
        vehicle_age_at_listing=age.where(age.ge(0) & age.mod(1).eq(0)).astype("Int64"),
        fuel_group=cars["fuel_type"].astype("string").str.strip().str.lower().map(FUEL_GROUP).astype("string"),
    )


def main():
    parser = argparse.ArgumentParser(description="Add descriptive fields to the local cleaned listings.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cars = pd.read_csv(args.input)
    result = enrich(cars)
    result.to_csv(args.output, index=False, mode="x")
    for name in ("vehicle_age_at_listing", "fuel_group"):
        count = int(result[name].notna().sum())
        coverage = count / len(result) if len(result) else 0
        print(f"{name}: {count:,}/{len(result):,} listings ({coverage:.1%})")


if __name__ == "__main__":
    main()
