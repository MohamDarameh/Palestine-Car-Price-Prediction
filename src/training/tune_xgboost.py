"""Tune XGBoost on grouped training folds; score the frozen fit separately."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

from src.evaluation.metrics import regression_metrics
from sklearn.model_selection import GridSearchCV

from src.data.data_loader import GROUP, load_manifest_holdout, load_manifest_training
from src.training.model_factory import build_xgboost_pipeline
from src.training.train import grouped_splitter


def parameter_grid():
    """Predeclare 24 regularized candidates plus the existing fixed baseline."""
    return [
        {"regressor__n_estimators": [100]},
        {
            "regressor__n_estimators": [200, 500],
            "regressor__max_depth": [3, 5, 7],
            "regressor__learning_rate": [0.03, 0.1],
            "regressor__min_child_weight": [1, 5],
            "regressor__subsample": [0.9],
            "regressor__colsample_bytree": [0.9],
            "regressor__reg_lambda": [5.0],
        },
    ]


def _write_json(path, value):
    json_text = json.dumps(value, indent=2, allow_nan=False)
    path.write_text(json_text + "\n", encoding="utf-8")


def _oof(estimator, X, y, folds):
    """Predict each training row using a fold model that did not train on it."""
    predictions = np.full(len(X), np.nan)
    fold_ids = np.zeros(len(X), dtype=int)
    scores = []

    for fold_number, (training_rows, validation_rows) in enumerate(folds, start=1):
        if (fold_ids[validation_rows] != 0).any():
            raise ValueError("Validation folds overlap.")

        # Each fold gets a fresh model and fits its preprocessing on training rows.
        model = clone(estimator)
        model.fit(X.iloc[training_rows], y.iloc[training_rows])

        fold_predictions = model.predict(X.iloc[validation_rows])
        predictions[validation_rows] = fold_predictions
        fold_ids[validation_rows] = fold_number

        fold_error = mean_absolute_error(y.iloc[validation_rows], fold_predictions)
        scores.append(float(fold_error))

    if not (fold_ids > 0).all():
        raise ValueError("Each training listing must have one out-of-fold prediction.")

    return predictions, fold_ids, scores


def tune(root, config, grid=None):
    """Use the team's GridSearchCV/MAE approach without accessing test targets."""
    final_evaluation = root / "models/xgboost_original_holdout_evaluation.json"
    if final_evaluation.exists():
        raise FileExistsError(
            "Final evaluation already exists; do not retune this experiment after test scoring."
        )

    # Load only the frozen training partition; the holdout is not used for tuning.
    features = config["data"]["features"]
    target = config["data"]["target"]
    train, provenance = load_manifest_training(root, features, target)

    X = train[features]
    y = pd.to_numeric(train[target], errors="raise")

    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Training asking prices must be finite and positive.")

    splitter = grouped_splitter(config)
    vehicle_groups = train[GROUP]
    folds = list(splitter.split(X, y, groups=vehicle_groups))

    for training_rows, validation_rows in folds:
        training_groups = set(vehicle_groups.iloc[training_rows])
        validation_groups = set(vehicle_groups.iloc[validation_rows])

        if training_groups & validation_groups:
            raise ValueError("A vehicle group crosses a validation fold.")

    # Search the same grouped folds, using validation MAE to select parameters.
    pipeline = build_xgboost_pipeline(random_state=config["training"]["random_state"])
    if grid is None:
        grid = parameter_grid()

    search = GridSearchCV(
        pipeline,
        grid,
        cv=folds,
        scoring="neg_mean_absolute_error",
        n_jobs=2,
        error_score="raise",
        refit=True,
    )

    print(
        f"Training rows: {len(X)} | Grouped folds: {len(folds)} | No final-test scoring",
        flush=True,
    )
    search.fit(X, y)
    candidates = search.cv_results_

    default_cv = None
    for candidate_index, parameters in enumerate(candidates["params"]):
        if parameters == {"regressor__n_estimators": 100}:
            default_cv = float(-candidates["mean_test_score"][candidate_index])
            break

    # Reproduce the selected model's fold scores and compare with the median baseline.
    predictions, fold_ids, scores = _oof(search.best_estimator_, X, y, folds)
    median_predictions, _, median_scores = _oof(
        DummyRegressor(strategy="median"),
        X,
        y,
        folds,
    )

    selected_cv = float(-search.best_score_)
    if not np.isclose(np.mean(scores), selected_cv):
        raise ValueError("Selected-model fold scores do not reproduce the search.")

    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    artifact = model_dir / "tuned_xgboost.joblib"

    validation_sizes = []
    for _, validation_rows in folds:
        validation_sizes.append(len(validation_rows))

    package_versions = {}
    for package in ("xgboost", "scikit-learn", "pandas", "numpy", "joblib"):
        package_versions[package] = version(package)

    metadata = {
        "run_type": "real_only_grouped_cv_tuning",
        "final_test_evaluated": False,
        "handoff": provenance,
        "features": features,
        "target": target,
        "currency": config["project"]["currency"],
        "selection_metric": "unweighted mean grouped validation MAE in ILS",
        "selection_uses_final_test": False,
        "parameter_grid": grid,
        "candidate_count": len(candidates["params"]),
        "selected_parameters": search.best_params_,
        "cv": {
            "splitter": "GroupKFold",
            "n_splits": splitter.n_splits,
            "shuffle": True,
            "random_state": splitter.random_state,
            "validation_rows_by_fold": validation_sizes,
        },
        "default_cv_mae_ils": default_cv,
        "selected_cv_mae_ils": selected_cv,
        "selected_cv_population_std_ils": float(np.std(scores)),
        "selected_fold_mae_ils": scores,
        "median_fold_mae_ils": median_scores,
        "selected_oof_metrics": regression_metrics(y, predictions),
        "median_oof_metrics": regression_metrics(y, median_predictions),
        "validation_caveat": "Selection and OOF diagnostics reuse tuning folds; not nested CV or final-test estimates.",
        "versions": package_versions,
    }

    # Stage the model and verify raw-row inference before replacing any tuned artifact.
    with TemporaryDirectory(dir=model_dir) as staging:
        staged = Path(staging) / artifact.name
        joblib.dump(search.best_estimator_, staged)
        reloaded = joblib.load(staged)

        after_loading = reloaded.predict(X.iloc[:3])
        before_saving = search.predict(X.iloc[:3])
        np.testing.assert_array_equal(after_loading, before_saving)

        metadata["artifact_sha256"] = sha256(staged.read_bytes()).hexdigest()
        staged.replace(artifact)

    _write_json(artifact.with_suffix(".json"), metadata)

    # Save candidate scores and out-of-fold diagnostics without scoring the holdout.
    parameter_descriptions = []
    for parameters in candidates["params"]:
        parameter_descriptions.append(json.dumps(parameters, sort_keys=True))

    table = pd.DataFrame(
        {
            "parameters": parameter_descriptions,
            "mean_validation_mae_ils": -candidates["mean_test_score"],
            "population_std_mae_ils": candidates["std_test_score"],
            "rank": candidates["rank_test_score"],
        }
    )

    for fold_index in range(len(folds)):
        table[f"fold_{fold_index + 1}_mae_ils"] = -candidates[f"split{fold_index}_test_score"]

    table.to_csv(model_dir / "xgboost_tuning_candidates.csv", index=False)

    diagnostics = train.copy()
    diagnostics["fold"] = fold_ids
    diagnostics["predicted_ils"] = predictions
    diagnostics["absolute_error_ils"] = np.abs(predictions - y.to_numpy())
    diagnostics["absolute_percentage_error"] = diagnostics["absolute_error_ils"] / y * 100
    diagnostics.to_csv(model_dir / "xgboost_oof_predictions.csv")

    print(f"Selected parameters: {search.best_params_}", flush=True)
    print(
        f"Default CV MAE: {default_cv} | Selected CV MAE: {selected_cv:,.2f} ILS",
        flush=True,
    )
    print("Saved tuned_xgboost.joblib and metadata; final test remains unscored.", flush=True)
    return metadata


def score_final(root, config):
    """Score a previously frozen model once on the original manifest holdout."""
    model_dir = root / "models"
    output = model_dir / "xgboost_original_holdout_evaluation.json"

    if output.exists():
        raise FileExistsError(
            "Final evaluation already exists; do not repeatedly reuse the holdout."
        )

    # Check the saved model and its training handoff before reading holdout scores.
    artifact = model_dir / "tuned_xgboost.joblib"
    metadata_path = artifact.with_suffix(".json")
    metadata_text = metadata_path.read_text(encoding="utf-8")
    metadata = json.loads(metadata_text)

    if metadata["selection_uses_final_test"]:
        raise ValueError("Expected the unchanged training-selected artifact.")

    artifact_digest = sha256(artifact.read_bytes()).hexdigest()
    if artifact_digest != metadata["artifact_sha256"]:
        raise ValueError("Expected the unchanged training-selected artifact.")

    features = metadata["features"]
    target = metadata["target"]

    if features != config["data"]["features"] or target != config["data"]["target"]:
        raise ValueError("Configuration differs from the frozen model schema.")

    test, provenance = load_manifest_holdout(root, features, target)
    if provenance != metadata["handoff"]:
        raise ValueError("The data handoff changed after tuning.")

    # Loading the frozen pipeline for scoring must not fit or tune a model.
    pipeline = joblib.load(artifact)
    predicted = pipeline.predict(test[features])
    metrics = regression_metrics(test[target], predicted)

    report = {
        "partition": "original manifest holdout, no post-review exclusions",
        "artifact_sha256": metadata["artifact_sha256"],
        "handoff": provenance,
        "metrics": metrics,
        "by_source": {
            str(source): regression_metrics(test[target].iloc[indices], predicted[indices])
            for source, indices in test.groupby(level="dataset_source").indices.items()
        },
        "reviewed_holdout": "Unavailable: listing_review_flags.csv not supplied; no reviewed exclusions applied.",
    }
    _write_json(output, report)

    diagnostics = test.copy()
    diagnostics["predicted_ils"] = predicted
    diagnostics["absolute_error_ils"] = np.abs(predicted - test[target].to_numpy())
    diagnostics.to_csv(model_dir / "xgboost_original_holdout_predictions.csv")
    print(json.dumps(report["metrics"], indent=2), flush=True)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Score the frozen tuned model, without tuning/refitting",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))

    if args.final_test:
        score_final(root, config)
    else:
        tune(root, config)


if __name__ == "__main__":
    main()
