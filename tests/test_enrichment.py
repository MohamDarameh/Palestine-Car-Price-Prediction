import pandas as pd

from scripts.enrich_listings import enrich


def test_enrichment_handles_missing_and_invalid_source_values():
    cars = pd.DataFrame({
        "listing_date": ["2025-06-01", None, None, "2024-08-01"],
        "published_month": ["2024-06", "2026-01", None, "2024-08"],
        "model_year": [2019, 2020, 2018, 2025],
        "fuel_type": [" Petrol ", "plug_in_hybrid", "unknown", "electric"],
    })
    result = enrich(cars)
    pd.testing.assert_frame_equal(result[cars.columns], cars)
    assert result["vehicle_age_at_listing"].iloc[:2].tolist() == [6, 6]
    assert result["vehicle_age_at_listing"].iloc[2:].isna().all()
    assert result["fuel_group"].dropna().tolist() == ["combustion", "hybrid", "electric"]
    assert pd.isna(result["fuel_group"].iloc[2])
