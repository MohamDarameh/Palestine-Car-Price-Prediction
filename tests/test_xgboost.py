import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, pstdev

import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.training.train import load_local_split, run_smoke_test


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


def test_shared_smoke_run_keeps_svr_and_xgboost_available(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "examples").mkdir()
    for filename in ("config.yaml", "examples/smoke_test_cars.csv"):
        copyfile(root / filename, tmp_path / filename)
    run_smoke_test(tmp_path, "all")
    for name in ("random_forest", "svr", "xgboost"):
        assert (tmp_path / "models" / f"smoke_test_{name}.joblib").is_file()
    metadata = json.loads((tmp_path / "models/smoke_test_xgboost.json").read_text(encoding="utf-8"))
    assert set(metadata["validation_mae_ils"]) == {"Median baseline", "Random Forest", "SVR", "XGBoost"}
    model = joblib.load(tmp_path / "models/smoke_test_xgboost.joblib")
    raw = pd.DataFrame([{
        "make": "Toyota", "model": "landcruiser", "model_year": 2018,
        "fuel_type": "Petrol",
    }])
    original = raw.copy(deep=True)
    canonical = raw.assign(model="Land Cruiser")
    np.testing.assert_allclose(model.predict(raw), model.predict(canonical))
    pd.testing.assert_frame_equal(raw, original)


def test_shared_grouped_folds_are_repeatable_and_keep_vehicles_together(tmp_path):
    (tmp_path / "data/processed").mkdir(parents=True)
    cars = pd.DataFrame([
        {
            "make": "Toyota", "model": "Corolla", "model_year": 2018,
            "fuel_type": "Petrol", "asking_price_ils": 30000 + row * 100,
            "vehicle_group": f"group-{row // 2}",
            "split": "train" if row < 20 else "test",
            "dataset_source": "isolated_test_fixture", "source_row": row,
        }
        for row in range(24)
    ])
    cars.to_csv(tmp_path / "data/processed/palestine_cars_70_30.csv", index=False)
    config = {
        "data": {
            "features": ["make", "model", "model_year", "fuel_type"],
            "target": "asking_price_ils",
        },
        "training": {"random_state": 42, "cv_folds": 5},
    }
    X, y, folds = load_local_split(tmp_path, config)
    _, _, repeated = load_local_split(tmp_path, config)
    test = cars.loc[cars["split"].eq("test")]
    groups = cars.loc[cars["split"].eq("train"), "vehicle_group"].reset_index(drop=True)
    assert len(X) == len(y) == 20 and len(test) == 4 and len(folds) == 5
    validation_rows = []
    for (training, validation), (same_training, same_validation) in zip(folds, repeated):
        assert set(groups.iloc[training]).isdisjoint(groups.iloc[validation])
        assert set(groups.iloc[validation]).isdisjoint(test["vehicle_group"])
        np.testing.assert_array_equal(training, same_training)
        np.testing.assert_array_equal(validation, same_validation)
        validation_rows.extend(validation)
    assert sorted(validation_rows) == list(range(len(X)))
