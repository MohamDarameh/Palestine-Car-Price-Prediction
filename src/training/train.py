"""Run the shared training smoke test with python -m src.training.train."""

from pathlib import Path
from statistics import mean

import joblib
import pandas as pd
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from src.data.preprocessing import build_pipeline
from src.evaluation.evaluate import evaluate


def main():
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cars = pd.read_csv(root / "examples" / "smoke_test_cars.csv")
    X = cars[config["data"]["features"]]
    y = cars[config["data"]["target"]]
    seed = config["training"]["random_state"]
    splitter = KFold(n_splits=config["training"]["cv_folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(X))
    forest = build_pipeline(RandomForestRegressor(random_state=seed))
    baseline = DummyRegressor(strategy="median")

    print("Smoke test on example data | Validation MAE in ILS")
    for name, estimator in [("Median baseline", baseline), ("Random Forest", forest)]:
        scores = evaluate(estimator, X, y, folds)
        print(f"{name}: folds {scores}, mean {mean(scores):,.0f}")

    forest.fit(X, y)
    path = root / "models" / "smoke_test_random_forest.joblib"
    joblib.dump(forest, path)
    reloaded = joblib.load(path)
    example = pd.DataFrame([{
        "make": "Toyota", "model": "Corolla", "model_year": 2018, "fuel_type": "Petrol",
    }])
    print(f"Reloaded pipeline | Example prediction: {reloaded.predict(example)[0]:,.0f} ILS")


if __name__ == "__main__":
    main()
