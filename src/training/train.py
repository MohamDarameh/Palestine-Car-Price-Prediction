"""Compare regressors on the team's local split or run the fictional smoke test."""

import argparse
from pathlib import Path
from statistics import mean

import joblib
import pandas as pd
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

from src.data.preprocessing import build_pipeline
from src.evaluation.evaluate import evaluate
from src.training.model_factory import build_svr_pipeline


def smoke_test(root, config):
    cars = pd.read_csv(root / "examples" / "smoke_test_cars.csv")
    X = cars[config["data"]["features"]]
    y = cars[config["data"]["target"]]
    seed = config["training"]["random_state"]
    splitter = KFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(X))
    forest = build_pipeline(RandomForestRegressor(random_state=seed))
    baseline = DummyRegressor(strategy="median")
    models = [
        ("Random Forest", forest, "random_forest"),
        ("SVR", build_svr_pipeline(), "svr"),
    ]

    print("Smoke test on example data | Validation MAE in ILS")
    for name, estimator in [("Median baseline", baseline)] + [
        (name, estimator) for name, estimator, _ in models
    ]:
        scores = evaluate(estimator, X, y, folds)
        print(f"{name}: folds {scores}, mean {mean(scores):,.0f}")

    example = pd.DataFrame([{
        "make": "Toyota", "model": "Corolla", "model_year": 2018, "fuel_type": "Petrol",
    }])
    (root / "models").mkdir(exist_ok=True)
    for name, estimator, filename in models:
        estimator.fit(X, y)
        path = root / "models" / f"smoke_test_{filename}.joblib"
        joblib.dump(estimator, path)
        reloaded = joblib.load(path)
        print(
            f"Reloaded {name} pipeline | Example prediction: "
            f"{reloaded.predict(example)[0]:,.0f} ILS"
        )


def load_local_split(root, config):
    cars = pd.read_csv(root / "data/processed/palestine_cars_70_30.csv")
    if cars["vehicle_group"].isna().any() or set(cars["split"]) != {"train", "test"}:
        raise ValueError("Each row needs a vehicle group and a train/test assignment.")
    train = cars.loc[cars["split"] == "train"]
    test_groups = cars.loc[cars["split"] == "test", "vehicle_group"]
    if set(train["vehicle_group"]) & set(test_groups):
        raise ValueError("A vehicle group occurs on both sides of the holdout.")

    features = config["data"]["features"]
    target = config["data"]["target"]
    X, y = train[features], train[target]
    seed = config["training"]["random_state"]
    splitter = GroupKFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups=train["vehicle_group"]))
    return X, y, folds


def train_local(root, config):
    X, y, folds = load_local_split(root, config)
    seed = config["training"]["random_state"]
    estimators = [
        ("Median baseline", DummyRegressor(strategy="median"), "median_baseline"),
        ("Random Forest", build_pipeline(RandomForestRegressor(random_state=seed)), "random_forest"),
        ("SVR", build_svr_pipeline(), "svr"),
    ]
    print(f"Train: {len(X)} rows | MAE in ILS")
    (root / "models").mkdir(exist_ok=True)
    for name, estimator, filename in estimators:
        scores = evaluate(estimator, X, y, folds)
        estimator.fit(X, y)
        print(f"{name}: grouped CV {mean(scores):,.2f}")
        joblib.dump(estimator, root / "models" / f"real_{filename}.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Use the fictional sample")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    if args.smoke_test:
        smoke_test(root, config)
    else:
        train_local(root, config)


if __name__ == "__main__":
    main()
