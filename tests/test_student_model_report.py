from types import SimpleNamespace

import pandas as pd
import pytest

from src.evaluation import student_model_report as report


def test_student_models_use_the_same_holdout_and_publish_only_aggregates(tmp_path, monkeypatch):
    prices = pd.Series(range(10000, 26000, 100), name="asking_price_ils")
    test = pd.DataFrame({"asking_price_ils": prices, "model_year": 2018})
    monkeypatch.setattr(report, "load_original_test", lambda root: test)
    forecasts = iter((prices + 100, prices - 200, prices))
    seen = []

    def fake_model(path):
        seen.append(path.name)
        forecast = next(forecasts).to_numpy()
        return SimpleNamespace(predict=lambda features: forecast)

    monkeypatch.setattr(report.joblib, "load", fake_model)
    config = {"data": {"target": "asking_price_ils", "features": ["model_year"]}}
    predictions, summary = report.compare(tmp_path, config)
    assert summary["original_test_listings"] == len(prices)
    assert seen == list(report.MODELS.values())
    assert summary["models"]["Linear Regression"]["mae_ils"] == pytest.approx(100)
    assert summary["models"]["Original Decision Tree"]["rmse_ils"] == pytest.approx(200)
    assert summary["models"]["Selected Decision Tree"]["r2"] == pytest.approx(1)
    assert len(report.price_groups(predictions)) == 8
    assert set(summary) == {"original_test_listings", "models"}
