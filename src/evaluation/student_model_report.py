"""Compare the saved PAL-13 models on the original holdout."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.evaluation.score_holdout import load_original_test


MODELS = {
    "Linear Regression": "real_training_only_linear_regression.joblib",
    "Original Decision Tree": "real_training_only_decision_tree.joblib",
    "Selected Decision Tree": "tuned_decision_tree.joblib",
}


def compare(root, config):
    test = load_original_test(root)
    actual = test[config["data"]["target"]]
    features = test[config["data"]["features"]]
    predictions = pd.DataFrame({"Actual": actual})
    metrics = {}
    for name, filename in MODELS.items():
        model = joblib.load(root / "models" / filename)
        predicted = model.predict(features)
        scores = {
            "mae_ils": mean_absolute_error(actual, predicted),
            "rmse_ils": root_mean_squared_error(actual, predicted),
            "r2": r2_score(actual, predicted),
        }
        predictions[name] = predicted
        metrics[name] = {"artifact": filename, **scores}
    return predictions, {"original_test_listings": len(test), "models": metrics}


def price_groups(predictions):
    groups = pd.qcut(predictions["Actual"], 8, duplicates="drop")
    grouped = predictions.groupby(groups, observed=True, sort=True)
    return grouped.median().loc[grouped.size().ge(20)]


def save_plot(groups, path):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    ceiling = float(groups.max().max()) / 1000
    ax.plot([0, ceiling], [0, ceiling], "--", color="#64756e", label="Perfect agreement")
    colors = ("#12604d", "#775582", "#bb6b2f")
    for name, color in zip(MODELS, colors, strict=True):
        ax.plot(groups["Actual"] / 1000, groups[name] / 1000, "o-", color=color, label=name)
    ax.set(
        xlabel="Median actual asking price (thousand ILS)",
        ylabel="Median predicted price (thousand ILS)",
        xlim=(0, ceiling * 1.06), ylim=(0, ceiling * 1.06),
    )
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output folder")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output folder.")
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    predictions, summary = compare(root, config)
    groups = price_groups(predictions)
    if groups.empty:
        raise ValueError("The holdout has no price groups with at least 20 listings.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "report"
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        save_plot(groups, staged / "actual-vs-predicted.png")
        staged.rename(args.output)

    print(f"Original holdout: {summary['original_test_listings']:,} listings")
    for name, scores in summary["models"].items():
        print(f"{name}: MAE {scores['mae_ils']:,.2f} ILS | RMSE {scores['rmse_ils']:,.2f} ILS | R2 {scores['r2']:.4f}")
    print(f"Saved the aggregate metrics and chart to {args.output}.")


if __name__ == "__main__":
    main()
