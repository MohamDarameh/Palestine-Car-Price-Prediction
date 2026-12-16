"""Small isolated vehicle coverage for UI tests; real parity uses team files."""

import pandas as pd
import pytest


@pytest.fixture
def app_training_reference(tmp_path, monkeypatch, request):
    if request.node.name == "test_svr_app_matches_script_before_rounding":
        return
    from src.data import vehicle_reference

    path = tmp_path / "app_reference.csv"
    pd.DataFrame([
        ["Toyota", "Corolla", 2018, "petrol", "toyota-1", "train"],
        ["Toyota", "Corolla", 2020, "petrol", "toyota-2", "train"],
        ["Toyota", "Yaris", 2020, "petrol", "toyota-3", "train"],
        ["Hyundai", "Elantra", 2023, "hybrid", "hyundai-1", "train"],
        ["Hyundai", "Tucson", 2020, "petrol", "hyundai-2", "train"],
        ["Volkswagen", "Golf", 2020, "petrol", "vw-1", "train"],
    ], columns=["make", "model", "model_year", "fuel_type", "vehicle_group", "split"]).to_csv(path, index=False)
    monkeypatch.setattr(vehicle_reference, "REFERENCE_PATH", path)
