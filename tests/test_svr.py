"""Behavior checks for the shared SVR pipeline on fictional listings."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.evaluation.evaluate import evaluate
from src.training.model_factory import build_svr_pipeline


def sample_data():
    root = Path(__file__).resolve().parents[1]
    cars = pd.read_csv(root / "examples" / "smoke_test_cars.csv")
    return cars.drop(columns="asking_price_ils"), cars["asking_price_ils"]


def test_svr_returns_original_price_units_after_save_and_reload(tmp_path):
    X, y = sample_data()
    model = build_svr_pipeline().fit(X, y)
    # An equivalent change of price units must also change predictions by 100.
    rescaled = build_svr_pipeline().fit(X, y * 100)
    unseen = pd.DataFrame([{
        "make": "Unseen make", "model": "Unseen model",
        "model_year": 2018, "fuel_type": "Unseen fuel",
    }])
    expected = model.predict(unseen)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(rescaled.predict(unseen), expected * 100)
    path = tmp_path / "svr.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(unseen), expected)


def test_validation_prices_do_not_affect_training():
    X, y = sample_data()
    train_rows, validation_rows = next(KFold(n_splits=5).split(X))
    folds = [(train_rows, validation_rows)]
    model = build_svr_pipeline().fit(X.iloc[train_rows], y.iloc[train_rows])
    expected = model.predict(X.iloc[validation_rows])
    changed = y.copy()
    changed.iloc[validation_rows] += 1_000_000
    # Even extreme held-out prices cannot change fitting or target scaling.
    scores = evaluate(build_svr_pipeline(), X, changed, folds)
    expected_mae = np.abs(changed.iloc[validation_rows].to_numpy() - expected).mean()
    np.testing.assert_allclose(scores, [expected_mae])
