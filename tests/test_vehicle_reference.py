"""Coverage comes exclusively from training groups, in UI and direct inference."""

import os

import pandas as pd
import pytest

from src.data import vehicle_reference as reference
from pages import inference


@pytest.fixture
def training_reference(tmp_path, monkeypatch):
    path = tmp_path / "support.csv"
    pd.DataFrame([
        ["Skoda", "Octavia", 2010, "diesel", "one", "train"],
        ["Skoda", "Octavia", 2015, "diesel", "one", "train"],
        ["Skoda", "Octavia", 2020, "diesel", "two", "train"],
        ["Skoda", "Octavia", 2026, "diesel", "held-out", "test"],
        ["Toyota", "Corolla", 2018, "petrol", "three", "train"],
        ["Toyota", "Test-only", 2020, "petrol", "held-out-two", "test"],
    ], columns=["make", "model", "model_year", "fuel_type", "vehicle_group", "split"]).to_csv(path, index=False)
    monkeypatch.setattr(reference, "REFERENCE_PATH", path)
    return path


def test_support_counts_distinct_groups_and_ignores_test_years(training_reference):
    assert reference.validate_vehicle("Skoda", "Octavia", 2015, "Diesel") == {
        "vehicle_groups": 2, "min_year": 2010, "max_year": 2020,
    }
    with pytest.raises(reference.UnsupportedVehicle, match="outside the training range"):
        reference.validate_vehicle("Skoda", "Octavia", 2026, "diesel")
    with pytest.raises(reference.UnsupportedVehicle, match="No training examples"):
        reference.vehicle_support("Toyota", "Test-only", "petrol")


@pytest.mark.parametrize("make,model,year,fuel,fragment", [
    ("Skoda", "Corolla", 2015, "diesel", "make-model combination"),
    ("Skoda", "Unknown", 2015, "diesel", "make-model combination"),
    ("Skoda", "Octavia", 1886, "diesel", "Invalid vehicle"),
    ("Skoda", "Octavia", 2021, "diesel", "outside the training range"),
    ("Skoda", "Octavia", 2015, "electric", "selected fuel type"),
])
def test_direct_inference_rejects_unsupported_values_before_prediction(
    training_reference, tmp_path, monkeypatch, make, model, year, fuel, fragment,
):
    fake = tmp_path / "model.joblib"
    fake.touch()
    monkeypatch.setattr(inference, "MODEL", fake)
    monkeypatch.setattr(inference, "_verified_pipeline", lambda *args: object())
    with pytest.raises(ValueError, match=fragment):
        inference.predict_price(make, model, year, fuel)


def test_reference_cache_reuses_reads_and_invalidates_when_file_changes(training_reference, monkeypatch):
    reference._read_reference.cache_clear()
    read = pd.read_csv
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counted)
    frame = reference.load_training_reference()
    frame.loc[:, "model"] = "caller mutation"
    assert "Octavia" in reference.load_training_reference()["model"].values
    assert len(calls) == 1
    with training_reference.open("a", encoding="utf-8") as stream:
        stream.write("Skoda,Octavia,2022,diesel,new-group,train\n")
    stat = training_reference.stat()
    os.utime(training_reference, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert reference.vehicle_support("Skoda", "Octavia", "diesel")["max_year"] == 2022
    assert len(calls) == 2


def test_reference_rejects_cross_partition_groups(training_reference):
    rows = pd.read_csv(training_reference)
    rows.loc[rows["split"].eq("test"), "vehicle_group"] = "one"
    rows.to_csv(training_reference, index=False)
    with pytest.raises(reference.ReferenceUnavailable):
        reference.load_training_reference()
