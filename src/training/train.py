"""Run the shared training smoke test with python -m src.training.train."""

import argparse
import json
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

import joblib
import pandas as pd
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from src.data.preprocessing import build_pipeline
from src.evaluation.evaluate import evaluate


def run_smoke_test(root, model_name):
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    data_path = "examples/smoke_test_cars.csv"
    cars = pd.read_csv(root / data_path)
    features = config["data"]["features"]
    target = config["data"]["target"]
    X = cars[features]
    y = cars[target]
    seed = config["training"]["random_state"]
    splitter = KFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(X))
    if model_name == "xgboost":
        from src.training.model_factory import build_xgboost_pipeline

        model = build_xgboost_pipeline(random_state=seed)
        display_name = "XGBoost"
    else:
        model = build_pipeline(RandomForestRegressor(random_state=seed))
        display_name = "Random Forest"

    print("Smoke test on example data | Validation MAE in ILS")
    metrics = {}
    for name, estimator in [("Median baseline", DummyRegressor(strategy="median")), (display_name, model)]:
        scores = evaluate(estimator, X, y, folds)
        average = mean(scores)
        std = pstdev(scores)
        metrics[name] = {"folds": scores, "mean": average, "population_std": std}
        print(f"{name}: folds {scores}, mean {average:,.2f}, std {std:,.2f}")

    model.fit(X, y)
    path = root / "models" / f"smoke_test_{model_name}.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    example = pd.DataFrame([{
        "make": "Toyota", "model": "Corolla", "model_year": 2018, "fuel_type": "Petrol",
    }])
    prediction = float(reloaded.predict(example)[0])
    if not isfinite(prediction):
        raise ValueError(f"Reloaded {display_name} returned a non-finite price")
    print(f"Reloaded pipeline | Example prediction: {prediction:,.2f} ILS")

    if model_name == "xgboost":
        params = model.named_steps["regressor"].get_params()
        metadata = {
            "run_type": "smoke_test",
            "dataset": data_path,
            "features": features,
            "target": target,
            "currency": config["project"]["currency"],
            "cv": {
                "splitter": "KFold",
                "n_splits": splitter.n_splits,
                "shuffle": splitter.shuffle,
                "random_state": splitter.random_state,
            },
            "parameters": {
                name: params[name]
                for name in ("objective", "tree_method", "n_estimators", "n_jobs", "random_state")
            },
            "validation_mae_ils": metrics,
            "versions": {
                package: version(package)
                for package in ("xgboost", "scikit-learn", "pandas", "numpy", "joblib")
            },
        }
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("random_forest", "xgboost"), default="random_forest")
    args = parser.parse_args()
    run_smoke_test(Path(__file__).resolve().parents[2], args.model)


if __name__ == "__main__":
    main()
