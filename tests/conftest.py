import pytest


@pytest.fixture
def offline_catalog(monkeypatch):
    import demo_catalog as catalog
    import pandas as pd

    if not (catalog.ROOT / catalog.DATA_PATH).exists():
        rows = [("Toyota", "Corolla", 2020, "petrol"),
                ("Hyundai", "Elantra", 2020, "hybrid"),
                ("Hyundai", "Tucson", 2021, "diesel")]
        fixture = catalog.VehicleCatalog(pd.DataFrame(rows, columns=catalog.FEATURES))
        from pages import prediction, inference
        for module in (prediction, inference):
            monkeypatch.setattr(module, "vehicle_catalog", lambda: fixture)
