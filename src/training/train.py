"""Compare regressors on the team's local split or run the fictional smoke test."""

import argparse
import json
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold

from src.data.data_loader import GROUP, load_manifest_training
from src.data.preprocessing import build_pipeline
from src.evaluation.evaluate import evaluate
from src.training.model_factory import build_svr_pipeline, build_xgboost_pipeline


def model_specs(seed, model_name="all"):
    """Build fresh models while sharing the same preprocessing and folds."""
    factories = {
        "random_forest": ("Random Forest", lambda: build_pipeline(RandomForestRegressor(random_state=seed))),
        "svr": ("SVR", build_svr_pipeline),
        "xgboost": ("XGBoost", lambda: build_xgboost_pipeline(random_state=seed)),
    }
    names = tuple(factories) if model_name == "all" else (model_name,)
    return [(factories[name][0], factories[name][1](), name) for name in names]


def run_smoke_test(root, model_name):
    """Retain PAL-15's original programmatic entry point for example-only checks."""
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    smoke_test(root, config, model_name)


def smoke_test(root, config, model_name="all"):
    cars = pd.read_csv(root / "examples" / "smoke_test_cars.csv")
    X = cars[config["data"]["features"]]
    y = cars[config["data"]["target"]]
    seed = config["training"]["random_state"]
    splitter = KFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(X))
    baseline = DummyRegressor(strategy="median")
    models = model_specs(seed, model_name)

    print("Smoke test on example data | Validation MAE in ILS")
    metrics = {}
    for name, estimator in [("Median baseline", baseline)] + [
        (name, estimator) for name, estimator, _ in models
    ]:
        scores = evaluate(estimator, X, y, folds)
        average, std = mean(scores), pstdev(scores)
        metrics[name] = {"folds": scores, "mean": average, "population_std": std}
        print(f"{name}: folds {scores}, mean {average:,.2f}, std {std:,.2f}")

    example = pd.DataFrame([{
        "make": "Toyota", "model": "Corolla", "model_year": 2018, "fuel_type": "Petrol",
    }])
    (root / "models").mkdir(exist_ok=True)
    for name, estimator, filename in models:
        estimator.fit(X, y)
        path = root / "models" / f"smoke_test_{filename}.joblib"
        joblib.dump(estimator, path)
        reloaded = joblib.load(path)
        prediction = float(reloaded.predict(example)[0])
        if not isfinite(prediction):
            raise ValueError(f"Reloaded {name} returned a non-finite price")
        print(f"Reloaded pipeline | Example prediction: {prediction:,.2f} ILS ({name})")
        if filename == "xgboost":
            params = estimator.named_steps["regressor"].get_params()
            metadata = {
                "run_type": "smoke_test",
                "dataset": "examples/smoke_test_cars.csv",
                "features": config["data"]["features"],
                "target": config["data"]["target"],
                "currency": config["project"]["currency"],
                "cv": {
                    "splitter": "KFold", "n_splits": splitter.n_splits,
                    "shuffle": splitter.shuffle, "random_state": splitter.random_state,
                },
                "parameters": {
                    key: params[key]
                    for key in ("objective", "tree_method", "n_estimators", "n_jobs", "random_state")
                },
                "validation_mae_ils": metrics,
                "versions": {
                    package: version(package)
                    for package in ("xgboost", "scikit-learn", "pandas", "numpy", "joblib")
                },
            }
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def grouped_splitter(config):
    settings = config["training"]
    return GroupKFold(
        n_splits=settings["cv_folds"], shuffle=True, random_state=settings["random_state"],
    )


def train_real_cv(root, config):
    """Compare on grouped training folds, then fit and verify a training-only artifact."""
    features = config["data"]["features"]
    target = config["data"]["target"]
    train, provenance = load_manifest_training(root, features, target)
    X, y = train[features], train[target]
    splitter = grouped_splitter(config)
    folds = list(splitter.split(X, y, groups=train[GROUP]))
    model = build_xgboost_pipeline(random_state=splitter.random_state)
    print(
        f"Cleaned data: {provenance['cleaned_rows']} | Train: {len(X)} | "
        f"Held-out: {provenance['test_rows']} | Training exclusions: "
        f"{provenance['training_exclusions']['rows']}"
    )
    print("Training-only grouped CV | Validation MAE in ILS")
    fold_sizes = [len(validation) for _, validation in folds]
    print(f"Validation rows by fold: {fold_sizes}")
    metrics = {}
    for name, estimator in (("Median baseline", DummyRegressor(strategy="median")), ("XGBoost", model)):
        scores = evaluate(estimator, X, y, folds)
        average, std = mean(scores), pstdev(scores)
        metrics[name] = {"folds": scores, "mean": average, "population_std": std}
        print(f"{name}: folds {scores}, mean {average:,.2f}, population std {std:,.2f}")

    model.fit(X, y)
    params = model.named_steps["regressor"].get_params()
    metadata = {
        "run_type": "real_training_only",
        "final_test_evaluated": False,
        "handoff": provenance,
        "features": features,
        "target": target,
        "currency": config["project"]["currency"],
        "cv": {
            "splitter": "GroupKFold",
            "n_splits": splitter.n_splits,
            "shuffle": splitter.shuffle,
            "random_state": splitter.random_state,
            "validation_rows_by_fold": fold_sizes,
        },
        "parameters": {
            key: params[key]
            for key in ("objective", "tree_method", "n_estimators", "n_jobs", "random_state")
        },
        "validation_mae_ils": metrics,
        "versions": {
            package: version(package)
            for package in ("xgboost", "scikit-learn", "pandas", "numpy", "joblib")
        },
    }
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    example = pd.DataFrame([{
        "make": "Toyota", "model": "Corolla", "model_year": 2018, "fuel_type": "Petrol",
    }])
    expected = float(model.predict(example)[0])
    with TemporaryDirectory(dir=model_dir) as staging:
        artifact = Path(staging) / "real_training_only_xgboost.joblib"
        sidecar = artifact.with_suffix(".json")
        joblib.dump(model, artifact)
        prediction = float(joblib.load(artifact).predict(example)[0])
        if not isfinite(prediction) or prediction != expected:
            raise ValueError("Reloaded XGBoost did not reproduce the finite example prediction.")
        sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        artifact.replace(model_dir / artifact.name)
        sidecar.replace(model_dir / sidecar.name)
    print(f"Reload verified | Example prediction: {prediction:,.2f} ILS")
    print("Final test was not evaluated.")


def load_local_split(root, config):
    cars = pd.read_csv(root / "data/processed/palestine_cars_70_30.csv")
    if cars["vehicle_group"].isna().any() or set(cars["split"]) != {"train", "test"}:
        raise ValueError("Each row needs a vehicle group and a train/test assignment.")
    train = cars.loc[cars["split"] == "train"]
    test = cars.loc[cars["split"] == "test"]
    if set(train["vehicle_group"]) & set(test["vehicle_group"]):
        raise ValueError("A vehicle group occurs on both sides of the holdout.")

    review_path = root / "data/reference/listing_review_flags.csv"
    if review_path.exists():
        reviews = pd.read_csv(review_path)
        excluded = reviews.loc[reviews["status"].eq("excluded_from_final_evaluation")]
        keys = ["dataset_source", "source_row"]
        excluded_keys = pd.MultiIndex.from_frame(excluded[keys])
        test_keys = pd.MultiIndex.from_frame(test[keys])
        if not excluded_keys.is_unique or not excluded_keys.isin(test_keys).all():
            raise ValueError("Each evaluation exclusion must identify a unique test listing.")
        remove = test_keys.isin(excluded_keys)
        if remove.sum() != len(excluded_keys):
            raise ValueError("An evaluation exclusion matched multiple test rows.")
        test = test.loc[~remove]

    features = config["data"]["features"]
    target = config["data"]["target"]
    X, y = train[features], train[target]
    folds = list(grouped_splitter(config).split(X, y, groups=train[GROUP]))
    return X, y, test, folds


def train_local(root, config, model_name="all"):
    X, y, test, folds = load_local_split(root, config)
    features = config["data"]["features"]
    target = config["data"]["target"]
    seed = config["training"]["random_state"]
    estimators = [
        ("Median baseline", DummyRegressor(strategy="median"), "median_baseline"),
    ] + model_specs(seed, model_name)
    print(f"Train: {len(X)} rows | Test: {len(test)} rows | MAE in ILS")
    (root / "models").mkdir(exist_ok=True)
    for name, estimator, filename in estimators:
        scores = evaluate(estimator, X, y, folds)
        estimator.fit(X, y)
        predictions = estimator.predict(test[features])
        holdout_mae = mean_absolute_error(test[target], predictions)
        print(f"{name}: grouped CV {mean(scores):,.2f} | test {holdout_mae:,.2f}")
        for source, indices in test.groupby("dataset_source").indices.items():
            error = mean_absolute_error(test[target].iloc[indices], predictions[indices])
            print(f"  {source} ({len(indices)} rows): {error:,.2f}")
        joblib.dump(estimator, root / "models" / f"real_{filename}.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test", action="store_true", help="Use the fictional sample")
    modes.add_argument("--real-data", action="store_true", help="Train XGBoost with grouped CV only")
    modes.add_argument("--final-test", action="store_true", help="Run the separate legacy final-test workflow")
    parser.add_argument(
        "--model", choices=("all", "random_forest", "svr", "xgboost"),
        help="Select a model; an explicit --model alone runs the smoke test",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    if args.real_data:
        if args.model not in (None, "xgboost"):
            parser.error("--real-data compares XGBoost with the training-median baseline")
        train_real_cv(root, config)
    elif args.final_test:
        train_local(root, config, args.model or "all")
    else:
        smoke_test(root, config, args.model or "all")


if __name__ == "__main__":
    main()
