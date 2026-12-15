import json
import sys
from math import isfinite
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data.data_loader import DATA_PATH, EXCLUSIONS_PATH, GROUP, KEYS, SPLIT_PATH, load_manifest_training
from src.training import train
from src.training import tune_xgboost


FEATURES = ["make", "model", "model_year", "fuel_type"]
TARGET = "asking_price_ils"


@pytest.fixture
def handoff(tmp_path):
    cars = pd.DataFrame({
        "dataset_source": "fixture",
        "source_row": range(13),
        GROUP: [f"group-{row // 2}" for row in range(12)] + ["excluded"],
        "split": ["train"] * 11 + ["test", "train"],
        "make": ["Toyota"] * 10 + ["Holdout"] * 2 + ["Excluded"],
        "model": "Corolla",
        "model_year": [2010 + row for row in range(13)],
        "fuel_type": "Petrol",
        TARGET: [30000 + row * 1000 for row in range(13)],
    })
    manifest = cars.loc[:11, [*KEYS, GROUP, "split"]].copy()
    manifest.loc[10, "split"] = "test"
    manifest = manifest.iloc[::-1]
    exclusions = cars.loc[[12], KEYS].assign(reason="fixture exclusion")
    for path, table in ((DATA_PATH, cars), (SPLIT_PATH, manifest), (EXCLUSIONS_PATH, exclusions)):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(destination, index=False)
    return tmp_path


def test_manifest_membership_exclusions_and_order(handoff):
    rows, summary = load_manifest_training(handoff, FEATURES, TARGET)
    assert list(rows.index.get_level_values("source_row")) == [str(row) for row in reversed(range(10))]
    assert set(rows["make"]) == {"Toyota"}
    assert summary["train_rows"] == 10
    assert summary["test_rows"] == 2
    assert summary["training_exclusions"]["rows"] == 1
    assert summary["embedded_split_disagreements"] == 1


@pytest.mark.parametrize(
    ("path", "row", "column", "value", "match"),
    [
        (DATA_PATH, 0, "source_row", "1", "duplicate listing keys"),
        (SPLIT_PATH, 0, "source_row", "10", "duplicate listing keys"),
        (SPLIT_PATH, 0, "source_row", "99", "unknown listing keys"),
        (SPLIT_PATH, 0, "dataset_source", "", "missing listing keys"),
        (SPLIT_PATH, 0, "split", "validation", "valid train/test labels"),
        (SPLIT_PATH, 0, GROUP, "", "missing vehicle groups"),
        (SPLIT_PATH, 0, GROUP, "different", "Vehicle groups differ"),
        (SPLIT_PATH, 1, "split", "train", "both sides of the holdout"),
        (EXCLUSIONS_PATH, 0, "source_row", "99", "exclusions contain unknown"),
        (EXCLUSIONS_PATH, 0, "source_row", "11", "original training partition"),
        (EXCLUSIONS_PATH, 0, "source_row", "0", "already omit"),
    ],
)
def test_manifest_rejects_invalid_handoffs(handoff, path, row, column, value, match):
    table = pd.read_csv(handoff / path, dtype=str)
    table.loc[row, column] = value
    table.to_csv(handoff / path, index=False)
    with pytest.raises(ValueError, match=match):
        load_manifest_training(handoff, FEATURES, TARGET)


def test_unaccounted_cleaned_listing_is_rejected(handoff):
    path = handoff / SPLIT_PATH
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing from both"):
        load_manifest_training(handoff, FEATURES, TARGET)


def test_manifest_folds_are_deterministic_and_grouped(handoff):
    rows, _ = load_manifest_training(handoff, FEATURES, TARGET)
    config = {"training": {"cv_folds": 5, "random_state": 42}}
    first = train.grouped_splitter(config).split(rows[FEATURES], rows[TARGET], groups=rows[GROUP])
    second = train.grouped_splitter(config).split(rows[FEATURES], rows[TARGET], groups=rows[GROUP])
    seen = []
    for (fitting, validation), (same_fitting, same_validation) in zip(first, second, strict=True):
        assert set(rows.iloc[fitting][GROUP]).isdisjoint(rows.iloc[validation][GROUP])
        np.testing.assert_array_equal(fitting, same_fitting)
        np.testing.assert_array_equal(validation, same_validation)
        seen.extend(validation)
    assert sorted(seen) == list(range(len(rows)))


def test_real_data_cli_uses_only_training_rows_and_reloads(handoff, monkeypatch, capsys):
    copyfile(Path(__file__).resolve().parents[1] / "config.yaml", handoff / "config.yaml")
    monkeypatch.setattr(train, "__file__", str(handoff / "src/training/train.py"))
    monkeypatch.setattr(sys, "argv", ["train", "--real-data", "--model", "xgboost"])
    predict = Pipeline.predict
    evaluate = train.evaluate

    def training_only_evaluate(estimator, X, y, folds):
        assert set(X["make"]) == {"Toyota"}
        assert y.max() == 39000
        return evaluate(estimator, X, y, folds)

    def training_only_predict(pipeline, X, **kwargs):
        assert set(X["make"]) == {"Toyota"}
        return predict(pipeline, X, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Manifest training invoked the combined CSV workflow.")

    monkeypatch.setattr(train, "evaluate", training_only_evaluate)
    monkeypatch.setattr(Pipeline, "predict", training_only_predict)
    monkeypatch.setattr(train, "train_local", forbidden)
    train.main()

    artifact = handoff / "models/real_training_only_xgboost.joblib"
    metadata = json.loads(artifact.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["final_test_evaluated"] is False
    assert metadata["cv"]["validation_rows_by_fold"] == [2] * 5
    assert set(metadata["validation_mae_ils"]) == {"Median baseline", "XGBoost"}
    pipeline = joblib.load(artifact)
    year_scaler = pipeline.named_steps["preprocess"].named_transformers_["year"].named_steps["scale"]
    assert year_scaler.n_samples_seen_ == 10
    raw = pd.DataFrame([dict(zip(FEATURES, ["Toyota", "Corolla", 2018, "Petrol"], strict=True))])
    prediction = float(pipeline.predict(raw)[0])
    assert isfinite(prediction)
    assert f"Example prediction: {prediction:,.2f} ILS" in capsys.readouterr().out


def test_tuning_freezes_training_selected_model_before_separate_holdout(handoff, monkeypatch):
    import yaml

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    holdout_loader = tune_xgboost.load_manifest_holdout
    fit = Pipeline.fit

    def training_only_fit(pipeline, X, y, **kwargs):
        assert set(X["make"]) == {"Toyota"}
        assert max(y) <= 39000
        return fit(pipeline, X, y, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Tuning requested holdout values or final scoring attempted to fit.")

    monkeypatch.setattr(Pipeline, "fit", training_only_fit)
    monkeypatch.setattr(tune_xgboost, "load_manifest_holdout", forbidden)
    metadata = tune_xgboost.tune(handoff, config, grid={"regressor__n_estimators": [2, 3]})
    assert metadata["selection_uses_final_test"] is False
    assert metadata["candidate_count"] == 2
    assert metadata["selected_oof_metrics"]["rows"] == 10
    diagnostics = pd.read_csv(handoff / "models/xgboost_oof_predictions.csv")
    assert len(diagnostics) == 10 and diagnostics["fold"].value_counts().eq(2).all()
    assert diagnostics.groupby(GROUP)["fold"].nunique().eq(1).all()
    assert np.mean(metadata["selected_fold_mae_ils"]) == pytest.approx(metadata["selected_cv_mae_ils"])

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(tune_xgboost, "load_manifest_holdout", holdout_loader)
    report = tune_xgboost.score_final(handoff, config)
    assert report["metrics"]["rows"] == 2
    assert report["artifact_sha256"] == metadata["artifact_sha256"]
    with pytest.raises(FileExistsError, match="already exists"):
        tune_xgboost.score_final(handoff, config)
    with pytest.raises(FileExistsError, match="do not retune"):
        tune_xgboost.tune(handoff, config)


def test_relative_errors_and_zero_price_denominators():
    metrics = tune_xgboost.regression_metrics([10000, 100000, 0], [5000, 95000, 100])
    assert metrics["mae_ils"] == pytest.approx(10100 / 3)
    assert metrics["percentage_error_rows"] == 2
    assert metrics["mape_percent"] == pytest.approx(27.5)
    assert metrics["within_10_percent"] == 50
    assert metrics["within_20_percent"] == 50
    assert tune_xgboost.regression_metrics([0], [100])["mape_percent"] is None
    with pytest.raises(ValueError, match="finite"):
        tune_xgboost.regression_metrics([100], [float("nan")])


def test_final_scoring_rejects_changed_artifact_before_loading(handoff):
    model_dir = handoff / "models"
    model_dir.mkdir()
    (model_dir / "tuned_xgboost.joblib").write_bytes(b"changed artifact")
    (model_dir / "tuned_xgboost.json").write_text(json.dumps({
        "selection_uses_final_test": False, "artifact_sha256": "not-the-artifact-hash",
    }))
    with pytest.raises(ValueError, match="unchanged"):
        tune_xgboost.score_final(handoff, {})


def test_pal17_search_uses_only_grouped_training_rows(handoff):
    from src.training.tune_linear_tree import search

    copyfile(Path(__file__).resolve().parents[1] / "config.yaml", handoff / "config.yaml")
    results = dict(search(handoff))
    assert {name: len(rows) for name, rows in results.items()} == {
        "linear_regression": 2, "decision_tree": 12,
    }
    for rows in results.values():
        assert [row[0] for row in rows] == sorted(row[0] for row in rows)
        assert all(len(scores) == 5 and isfinite(mae) for mae, _, scores in rows)

    # Changing only held-out prices must not change any fold score or ranking.
    cars = pd.read_csv(handoff / DATA_PATH)
    cars.loc[cars.source_row.isin([10, 11]), TARGET] = 9999999
    cars.to_csv(handoff / DATA_PATH, index=False)
    assert dict(search(handoff)) == results


def test_shared_trainer_respects_manifest_order(handoff):
    from src.training.train import load_local_split

    root = handoff
    config = {
        "data": {"features": FEATURES, "target": TARGET},
        "training": {"random_state": 42, "cv_folds": 5},
    }
    features = config["data"]["features"]
    target = config["data"]["target"]
    train, _ = load_manifest_training(root, features, target)
    X, y, folds = load_local_split(root, config)
    assert X.equals(train[features])
    assert y.equals(train[target])
    assert len(folds) == config["training"]["cv_folds"]
