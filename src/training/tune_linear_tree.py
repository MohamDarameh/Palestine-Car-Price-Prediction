"""Compare Linear Regression and Decision Tree settings on the training folds."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import joblib
import yaml
from sklearn.model_selection import GridSearchCV

from src.data.data_loader import GROUP, load_manifest_training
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
        [(_, model, _)] = model_specs(config["training"]["random_state"], name)
        search = GridSearchCV(
            model, {"regressor__" + key: values for key, values in grid.items()},
            cv=folds, scoring="neg_mean_absolute_error", refit=False, error_score="raise",
        )
        search.fit(X, y)
        candidates = []
        for index, params in enumerate(search.cv_results_["params"]):
            options = {key: params["regressor__" + key] for key in grid}
            scores = [-float(search.cv_results_[f"split{i}_test_score"][index]) for i in range(len(folds))]
            candidates.append((mean(scores), options, scores))
        yield name, sorted(candidates, key=lambda row: row[0])


def save_tree(root, result):
    average, options, scores = result
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    features = config["data"]["features"]
    target = config["data"]["target"]
    seed = config["training"]["random_state"]
    train, handoff = load_manifest_training(root, features, target)
    [(_, tree, _)] = model_specs(seed, "decision_tree")
    tree.set_params(**{"regressor__" + name: value for name, value in options.items()})
    tree.fit(train[features], train[target])

    folder = root / "models"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        model = Path(temporary) / "tuned_decision_tree.joblib"
        joblib.dump(tree, model)
        info = {
            "model": "Decision Tree",
            "parameters": {"criterion": "absolute_error", **options, "random_state": seed},
            "training_rows": len(train),
            "validation_mae_ils": {"folds": scores, "mean": average, "sd": pstdev(scores)},
            "handoff": handoff,
            "artifact_sha256": sha256(model.read_bytes()).hexdigest(),
            "final_test_evaluated": False,
        }
        summary = model.with_suffix(".json")
        summary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        model.replace(folder / model.name)
        summary.replace(folder / summary.name)
    print("Saved models/tuned_decision_tree.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-tree", action="store_true", help="Fit and save the selected tree on training data")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    for name, results in search(root):
        print(name)
        for rank, (mae, params, scores) in enumerate(results, 1):
            print(rank, params, f"MAE {mae:.2f} SD {pstdev(scores):.2f}",
                  [round(v, 2) for v in scores], flush=True)
        if args.save_tree and name == "decision_tree":
            save_tree(root, results[0])


if __name__ == "__main__":
    main()
