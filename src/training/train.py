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
from src.training.model_factory import build_svr_pipeline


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


if __name__ == "__main__":
    main()
