"""Reproduce both reported test MAEs from the saved models."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from src.data.data_loader import LISTING_KEYS, REVIEW_PATH, load_holdout_split, reviewed_holdout

REPORTED_TEST_COUNT = 1748
REPORTED_EXCLUSIONS = [("Cars4Sale.ps", 3253)]
MODELS = [
    ("Training-median baseline", "real_median_baseline.joblib"),
    ("Tuned Random Forest", "tuned_random_forest.joblib"),
    ("Tuned SVR", "tuned_svr.joblib"),
]


def load_original_test(root):
    _, test = load_holdout_split(root)
    if (len(test) != REPORTED_TEST_COUNT or test[LISTING_KEYS].isna().any().any()
            or test.duplicated(LISTING_KEYS).any()):
        raise ValueError(f"Expected {REPORTED_TEST_COUNT:,} test listings with distinct source keys.")
    return test


def score_reported_holdout(root, config, models=MODELS):
    test = load_original_test(root)

    reviewed = reviewed_holdout(
        test, root / REVIEW_PATH, expected_exclusions=REPORTED_EXCLUSIONS,
    )
    features = config["data"]["features"]
    target = config["data"]["target"]
    original_heading = f"Original test (n={len(test):,})"
    reviewed_heading = ("After review" if reviewed is None
                        else f"After review (n={len(reviewed):,})")
    print("Saved-model test MAE (ILS)")
    print(f"| Model | {original_heading} | {reviewed_heading} |")
    print("| --- | ---: | ---: |")
    for name, filename in models:
        model = joblib.load(root / "models" / filename)
        predictions = pd.Series(model.predict(test[features]), index=test.index)
        original_mae = mean_absolute_error(test[target], predictions)
        reviewed_mae = "Unavailable"
        if reviewed is not None:
            score = mean_absolute_error(reviewed[target], predictions.loc[reviewed.index])
            reviewed_mae = f"{score:,.2f}"
        print(f"| {name} | {original_mae:,.2f} | {reviewed_mae} |")

    if reviewed is None:
        print(f"Reviewed test MAE is unavailable because {REVIEW_PATH.as_posix()} is missing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Trusted fitted pipeline under models/")
    args = parser.parse_args()
    models = MODELS
    if args.model:
        if args.model.name != str(args.model) or args.model.suffix != ".joblib":
            parser.error("Supply a .joblib filename under models/")
        models = [(args.model.stem, args.model.name)]
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    score_reported_holdout(root, config, models)


if __name__ == "__main__":
    main()
