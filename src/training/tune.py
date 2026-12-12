"""Tune local models on the shared training folds and score the selected fits."""

from pathlib import Path

import joblib
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV

from src.data.preprocessing import build_pipeline
from src.training.model_factory import build_svr_pipeline
from src.training.train import load_local_split


def main():
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    X, y, test, folds = load_local_split(root, config)
    forest = RandomForestRegressor(random_state=config["training"]["random_state"])
    searches = [
        ("random_forest", build_pipeline(forest), {
            "regressor__max_features": [1.0, 0.5],
            "regressor__min_samples_leaf": [1, 2, 4],
            "regressor__max_depth": [None, 20],
        }),
        ("svr", build_svr_pipeline(), {
            "regressor__regressor__C": [1, 4, 16],
            "regressor__regressor__epsilon": [0.03, 0.1],
            "regressor__regressor__gamma": ["scale", 0.08, 0.5],
        }),
    ]
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    for name, pipeline, grid in searches:
        search = GridSearchCV(pipeline, grid, cv=folds, scoring="neg_mean_absolute_error",
                              n_jobs=4, error_score="raise")
        search.fit(X, y)
        defaults = pipeline.get_params()
        params = search.cv_results_["params"]
        original = params.index({key: defaults[key] for key in grid})
        old_cv = -search.cv_results_["mean_test_score"][original]
        print(f"{name} {search.best_params_}")
        print(f"Grouped CV MAE (ILS): {old_cv:,.2f} -> {-search.best_score_:,.2f}")
        predictions = search.predict(test[config["data"]["features"]])
        mae = mean_absolute_error(test[config["data"]["target"]], predictions)
        print(f"Test MAE (ILS): {mae:,.2f}")
        joblib.dump(search.best_estimator_, model_dir / f"tuned_{name}.joblib")


if __name__ == "__main__":
    main()
