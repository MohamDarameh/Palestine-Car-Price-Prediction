"""Training-only vehicle choices with a limited fallback for offline demos."""

from functools import lru_cache

import pandas as pd

from paths import project_path

DEMO_MODELS = {
    "Toyota": ("Corolla", "Yaris"),
    "Hyundai": ("Elantra", "Tucson"),
    "Volkswagen": ("Golf", "Passat"),
}
MAKE_LABELS = {
    "Toyota": "تويوتا",
    "Hyundai": "هيونداي",
    "Volkswagen": "فولكس فاجن",
}
FUEL_LABELS = {
    "Petrol": "بنزين",
    "Diesel": "ديزل",
    "Hybrid": "هجين",
    "Electric": "كهرباء",
}
MIN_MODEL_YEAR = 1980
MAX_MODEL_YEAR = 2026
FUEL_LABELS["Plug_in_hybrid"] = "هجين قابل للشحن"


@lru_cache(maxsize=4)
def _training_catalog(path, modified):
    cars = pd.read_csv(path, usecols=["split", "make", "model"])
    train = cars.loc[cars["split"].eq("train"), ["make", "model"]].dropna()
    return {make: tuple(sorted(rows["model"].unique()))
            for make, rows in train.groupby("make")}


def vehicle_catalog():
    path = project_path("data", "processed", "palestine_cars_70_30.csv")
    try:
        return _training_catalog(path, path.stat().st_mtime_ns) or DEMO_MODELS
    except (OSError, ValueError):
        return DEMO_MODELS
