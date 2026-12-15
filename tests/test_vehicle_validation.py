import pandas as pd
import pytest

import demo_catalog as catalog
from src.data.preprocessing import MODEL_ALIASES


@pytest.fixture
def vehicles():
    rows = [("Toyota", "Corolla", 2020, "petrol")] * 5 + [
        ("Toyota", "Corolla", 2022, "hybrid"),
        ("Volkswagen", "Golf", 2018, "diesel"),
    ]
    return catalog.VehicleCatalog(pd.DataFrame(rows, columns=catalog.FEATURES))


def test_coverage(vehicles):
    check = vehicles.validate
    assert vehicles.years["Toyota", "Corolla"] == (2020, 2022)
    assert not check("Toyota", "Corolla", 2020, " PETROL ")[1]
    assert "1" in check("Toyota", "Corolla", 2022, "Hybrid")[1][0]
    assert len(check("Toyota", "Corolla", 2021, "Hybrid")[1]) == 1
    assert len(check("Toyota", "Corolla", 2019, "Hybrid")[1]) == 2


@pytest.mark.parametrize("year", [True, 2020.0, "2020", None, -1, 1979, 2027])
def test_bad_year(vehicles, year):
    with pytest.raises(ValueError):
        vehicles.validate("Toyota", "Corolla", year, "petrol")


@pytest.mark.parametrize("make,model,fuel", [
    ("VW", "Golf", "diesel"), ("Toyota", "Golf", "diesel"),
    ("Toyota", "Corolla", "diesel"), ("Toyota", "", "petrol"),
    (None, "Corolla", "petrol"), ("Toyota", [], "petrol"),
    ("Toyota", "Corolla", 1), ("Toyota", "Corolla", "petrol\n"),
])
def test_unsupported(vehicles, make, model, fuel):
    with pytest.raises(ValueError):
        vehicles.validate(make, model, 2020, fuel)


@pytest.mark.parametrize("key,name", MODEL_ALIASES.items())
def test_scoped_alias(key, name):
    make, alias = key
    rows = [(make, alias, 2020, "petrol"), ("Other", name, 2020, "petrol")]
    vehicles = catalog.VehicleCatalog(pd.DataFrame(rows, columns=catalog.FEATURES))
    assert vehicles.models[make] == (name,)
    frame, messages = vehicles.validate(make, alias, 2020, "Petrol")
    assert frame.at[0, "model"] == name
    assert "1" in messages[0]
    with pytest.raises(ValueError):
        vehicles.validate("Other", alias, 2020, "petrol")


def test_missing_private_files(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="بيانات التدريب"):
        catalog.vehicle_catalog()


def test_manifest_controls_catalog(tmp_path, monkeypatch):
    # Embedded labels deliberately disagree with the authoritative manifest.
    data = pd.DataFrame({
        "dataset_source": ["sample"] * 3, "source_row": [1, 2, 3],
        "vehicle_group": ["a", "b", "c"], "split": ["test", "train", "train"],
        "make": ["Toyota"] * 3, "model": ["Corolla", "Corolla", "Excluded"],
        "model_year": [2020, 2019, 2021], "fuel_type": ["petrol", "diesel", "hybrid"],
        "asking_price_ils": [1, 2, 3],
    })
    manifest = data.iloc[:2].copy()
    manifest["split"] = ["train", "test"]
    excluded = data.iloc[2:].assign(reason="invalid")
    for path, rows in [(catalog.DATA_PATH, data), (catalog.SPLIT_PATH, manifest),
                       (catalog.EXCLUSIONS_PATH, excluded)]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(tmp_path / path, index=False)
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    vehicles = catalog.vehicle_catalog()
    assert vehicles.models == {"Toyota": ("Corolla",)}
    assert vehicles.years == {("Toyota", "Corolla"): (2020,)}
    assert vehicles.fuels == {("Toyota", "Corolla"): ("Petrol",)}
