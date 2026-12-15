import pandas as pd

from src.data.preprocessing import normalize_model_names


def test_model_aliases_are_manufacturer_specific():
    cars = pd.DataFrame({
        "make": ["Hyundai", "Toyota", "MG", "Hyundai", "Ford"],
        "model": ["santafe", "landcruiser", "mg3", "h1", "santafe"],
    })
    before = cars.copy()
    result = normalize_model_names(cars)
    assert result["model"].tolist() == ["Santa Fe", "Land Cruiser", "MG 3", "H-1", "santafe"]
    pd.testing.assert_frame_equal(cars, before)
