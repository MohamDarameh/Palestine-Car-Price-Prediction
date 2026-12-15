"""Run python -m src.evaluation.error_analysis from the repository root."""
from pathlib import Path

import pandas as pd
import yaml

from src.data.data_loader import load_manifest_training
from src.data.preprocessing import normalize_model_names
from src.evaluation.extended import compare, load_original_test
from src.evaluation.metrics import regression_metrics

PAIR = ["make", "model"]
FULL = PAIR + ["model_year", "fuel_type"]


def segments(train, test):
    train, test = map(normalize_model_names, (train, test))
    if any(frame[FULL].isna().any().any() for frame in (train, test)):
        raise ValueError("Missing inputs require fitted imputation before grouping")

    def counts(keys):
        sizes = train.groupby(keys).size()
        return sizes.reindex(pd.MultiIndex.from_frame(test[keys]), fill_value=0).to_numpy()

    exact, pairs = counts(FULL), counts(PAIR)
    groups = test[["make", "fuel_type", "dataset_source"]].copy()
    groups["vehicle"] = test.make + " / " + test.model
    groups["coverage"] = "unseen pair"
    groups.loc[pairs > 0, "coverage"] = "known pair only"
    groups.loc[exact > 0, "coverage"] = "exact"
    for key, values in [("exact_count", exact), ("pair_count", pairs)]:
        groups[key] = pd.cut(values, [-1, 0, 2, 5, 10, 25, float("inf")],
                             labels=["0", "1-2", "3-5", "6-10", "11-25", "26+"])
    groups["year"] = pd.cut(test.model_year, [-float("inf"), 2009, 2014, 2019, 2024, float("inf")],
                            labels=["<2010", "2010-14", "2015-19", "2020-24", "2025+"])
    prices = test.asking_price_ils
    groups["price"] = pd.cut(prices, [-float("inf"), 50000, 100000, 150000, float("inf")],
                             right=False, labels=["<50k", "50-<100k", "100-<150k", "150-200k"]).astype(str)
    groups.loc[prices > 200000, "price"] = ">200k"
    groups["overall"] = "All"
    return groups


def aggregate(groups, actual, predictions):
    rows = []
    for dimension in groups:
        for group, idx in groups.groupby(dimension, observed=True, dropna=False).groups.items():
            y = actual.loc[idx]
            for name, prediction in predictions.items():
                error = prediction.loc[idx] - y
                row = dict(dimension=dimension, group=group, predictor=name, rows=len(y),
                           reliability="suppressed" if len(y) < 5 else "small" if len(y) < 30 else "descriptive")
                if len(y) >= 5:
                    row.update(regression_metrics(y, prediction.loc[idx]))
                    row.update(bias_ils=error.mean(), over_pct=100 * (error > 0).mean(),
                               total_ae_ils=error.abs().sum())
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))["data"]
    train, _ = load_manifest_training(root, config["features"], config["target"])
    test = load_original_test(root)
    predictions = {}
    compare(root, primary_predictions=predictions)
    groups = segments(train, test)
    actual = test[config["target"]]
    error = predictions["Tuned SVR"] - actual
    tail = error.abs() >= error.abs().quantile(.95)
    folder = root / "reports/error_analysis"
    folder.mkdir(exist_ok=True, parents=True)
    for filename, mask in [("groups", actual.notna()), ("svr_tail", tail)]:
        table = aggregate(groups.loc[mask], actual, predictions)
        table.to_csv(folder / (filename + ".csv"), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
