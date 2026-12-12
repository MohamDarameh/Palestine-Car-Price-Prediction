import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, pstdev

import joblib
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.training.train import run_smoke_test


def test_xgboost_smoke_workflow_saves_predictive_pipeline_and_metrics(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "examples").mkdir()
    for filename in ("config.yaml", "examples/smoke_test_cars.csv"):
        copyfile(root / filename, tmp_path / filename)

    run_smoke_test(tmp_path, "xgboost")

    output = capsys.readouterr().out
    assert "Smoke test on example data | Validation MAE in ILS" in output
    assert "Reloaded pipeline | Example prediction:" in output
    artifact = tmp_path / "models" / "smoke_test_xgboost.joblib"
    pipeline = joblib.load(artifact)
    regressor = pipeline.named_steps["regressor"]
    assert isinstance(regressor, XGBRegressor)
    raw_input = pd.DataFrame([{
        "make": "Unseen make",
        "model": "Unseen model",
        "model_year": float("nan"),
        "fuel_type": "Petrol",
    }])
    predictions = pipeline.predict(raw_input)
    assert predictions.shape == (1,)
    assert isfinite(float(predictions[0]))
    transformed = pipeline.named_steps["preprocess"].transform(raw_input)
    assert predictions[0] == pytest.approx(regressor.predict(transformed)[0])

    metadata = json.loads(artifact.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["run_type"] == "smoke_test"
    assert metadata["currency"] == "ILS"
    assert metadata["target"] == "asking_price_ils"
    assert metadata["features"] == list(raw_input.columns)
    assert metadata["cv"] == {
        "splitter": "KFold", "n_splits": 5, "shuffle": True, "random_state": 42,
    }
    for name, value in metadata["parameters"].items():
        assert regressor.get_params()[name] == value

    scores_by_model = metadata["validation_mae_ils"]
    assert set(scores_by_model) == {"Median baseline", "XGBoost"}
    for scores in scores_by_model.values():
        assert len(scores["folds"]) == 5
        assert all(isfinite(score) and score >= 0 for score in scores["folds"])
        assert scores["mean"] == pytest.approx(mean(scores["folds"]))
        assert scores["population_std"] == pytest.approx(pstdev(scores["folds"]))
