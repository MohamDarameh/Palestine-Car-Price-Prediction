"""PAL-17 follow-up. Run python -m src.training.tune_linear_tree from the repo root.

Print all candidate scores without fitting on or scoring the final holdout.
The earlier PAL-13 artifacts and their published test results stay unchanged.
"""
from pathlib import Path
from statistics import mean, pstdev

import yaml
from sklearn.model_selection import ParameterGrid

from src.data.data_loader import GROUP, load_manifest_training
from src.evaluation.evaluate import evaluate
from src.training.train import grouped_splitter, model_specs


GRIDS = {
    "linear_regression": {"fit_intercept": [True, False]},
    "decision_tree": {"max_depth": [8, 12, 16, None], "min_samples_leaf": [2, 5, 10]},
}


def search(root):
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    features = config["data"]["features"]
    target = config["data"]["target"]
    train, _ = load_manifest_training(root, features, target)
    X, y, groups = train[features], train[target], train[GROUP]
    folds = list(grouped_splitter(config).split(X, y, groups=groups))
    if any(set(groups.iloc[a]) & set(groups.iloc[b]) for a, b in folds):
        raise ValueError("Vehicle group crossed a validation boundary.")
    print("Validation sizes:", [len(b) for _, b in folds])
    for name, grid in GRIDS.items():
        candidates = []
        for options in ParameterGrid(grid):
            [(_, model, _)] = model_specs(config["training"]["random_state"], name)
            model.set_params(**{"regressor__" + k: v for k, v in options.items()})
            scores = evaluate(model, X, y, folds)
            candidates.append((mean(scores), options, scores))
        yield name, sorted(candidates, key=lambda row: row[0])


if __name__ == "__main__":
    for name, results in search(Path(__file__).resolve().parents[2]):
        print(name)
        for rank, (mae, params, scores) in enumerate(results, 1):
            print(rank, params, f"MAE {mae:.2f} SD {pstdev(scores):.2f}",
                  [round(v, 2) for v in scores], flush=True)
