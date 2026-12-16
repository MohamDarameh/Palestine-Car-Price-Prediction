"""Training-only vehicle choices with a limited fallback for offline demos."""

from src.data.vehicle_reference import ReferenceUnavailable, load_training_reference

DEMO_MODELS = {
    "Toyota": ("Corolla", "Yaris"),
    "Hyundai": ("Elantra", "Tucson"),
    "Volkswagen": ("Golf", "Passat"),
}
MAKE_LABELS = {
    "Toyota": "Toyota",
    "Hyundai": "Hyundai",
    "Volkswagen": "Volkswagen",
}
FUEL_LABELS = {
    "Petrol": "Petrol",
    "Diesel": "Diesel",
    "Hybrid": "Hybrid",
    "Electric": "Electric",
}
MIN_MODEL_YEAR = 1980
MAX_MODEL_YEAR = 2026
FUEL_LABELS["Plug_in_hybrid"] = "Plug-in hybrid"


def vehicle_catalog():
    try:
        train = load_training_reference()
        return {make: tuple(sorted(rows["model"].unique()))
                for make, rows in train.groupby("make")}
    except ReferenceUnavailable:
        return DEMO_MODELS


def catalog_is_demo():
    try:
        load_training_reference()
        return False
    except ReferenceUnavailable:
        return True
