"""Training-only vehicle support for the form and raw-row inference."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocessing import normalize_model_names


REFERENCE_PATH = Path(__file__).resolve().parents[2] / "data/processed/palestine_cars_70_30.csv"


class ReferenceUnavailable(ValueError):
    """The approved training reference cannot establish input coverage."""


class UnsupportedVehicle(ValueError):
    """A requested vehicle has no supported training coverage."""


@lru_cache(maxsize=4)
def _read_reference(path, modified_ns, size):
    cars = pd.read_csv(BytesIO(Path(path).read_bytes()), usecols=[
        "make", "model", "model_year", "fuel_type", "vehicle_group", "split",
    ])
    if cars["split"].isna().any() or not set(cars["split"]) <= {"train", "test"}:
        raise ValueError("Invalid split labels")
    if cars["vehicle_group"].isna().any():
        raise ValueError("Missing vehicle groups")
    train = cars.loc[cars["split"].eq("train")].copy()
    test_groups = set(cars.loc[cars["split"].eq("test"), "vehicle_group"])
    if set(train["vehicle_group"]) & test_groups:
        raise ValueError("A vehicle group crosses the train/test split")
    train = normalize_model_names(train)
    train["fuel_type"] = train["fuel_type"].astype("string").str.strip().str.lower()
    train["model_year"] = pd.to_numeric(train["model_year"], errors="coerce")
    train = train.dropna(subset=["make", "model", "fuel_type", "model_year"])
    valid_year = np.isfinite(train["model_year"]) & train["model_year"].mod(1).eq(0)
    train = train.loc[valid_year & train["model_year"].ge(1980)]
    if train.empty:
        raise ValueError("No valid training reference rows")
    return train


def load_training_reference():
    """Invalidate cached loading when the reference file changes; return a copy."""
    try:
        stat = REFERENCE_PATH.stat()
        return _read_reference(str(REFERENCE_PATH), stat.st_mtime_ns, stat.st_size).copy()
    except (OSError, ValueError) as exc:
        raise ReferenceUnavailable(
            "Vehicle reference data is unavailable. A supported estimate cannot be issued."
        ) from exc


def vehicle_support(make, model, fuel_type):
    """Count distinct recorded vehicle groups across all years, never test rows."""
    cars = load_training_reference()
    pair = normalize_model_names(pd.DataFrame([{"make": make, "model": model}])).iloc[0]
    matching = cars.loc[cars["make"].eq(pair["make"]) & cars["model"].eq(pair["model"])]
    if matching.empty:
        raise UnsupportedVehicle("No training examples for the selected make-model combination.")
    matching = matching.loc[matching["fuel_type"].eq(fuel_type.strip().lower())]
    if matching.empty:
        raise UnsupportedVehicle("No training examples for this model with the selected fuel type.")
    return {
        "vehicle_groups": int(matching["vehicle_group"].nunique()),
        "min_year": int(matching["model_year"].min()),
        "max_year": int(matching["model_year"].max()),
    }


def validate_vehicle(make, model, model_year, fuel_type):
    support = vehicle_support(make, model, fuel_type)
    if type(model_year) is not int or not support["min_year"] <= model_year <= support["max_year"]:
        raise UnsupportedVehicle(
            f"Model year is outside the training range for these specifications "
            f"({support['min_year']}–{support['max_year']}). No price is shown outside this range."
        )
    return support
