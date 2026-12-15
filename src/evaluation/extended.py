"""Score trusted private artifacts once, then subset predictions for sensitivity."""
import json
import warnings
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.exceptions import InconsistentVersionWarning

from src.data.data_loader import KEYS, REVIEW_PATH, load_manifest_holdout, reviewed_holdout
from src.data.preprocessing import normalize_model_names
from src.evaluation.metrics import regression_metrics
from src.evaluation.score_holdout import MODELS, REPORTED_EXCLUSIONS, load_original_test

ARTIFACTS = [
    *MODELS,
    ("Linear Regression", "real_training_only_linear_regression.joblib"),
    ("Tuned Decision Tree", "tuned_decision_tree.joblib"),
    ("Tuned XGBoost", "tuned_xgboost.joblib"),
]
# PAL-20, except the selected tree's pre-price-review score in docs/linear-and-tree.md.
REFERENCE = {
    "Training-median baseline": (35646.02, 35635.26),
    "Tuned Random Forest": (13674.02, 13601.89),
    "Tuned SVR": (12020.06, 11947.68),
    "Linear Regression": (16738.01, 16665.29),
    "Tuned Decision Tree": (14769.69, None),
    "Tuned XGBoost": (12968.66, 12899.38),
}
# Snapshot of trusted local binaries. Never auto-accept a replacement.
PINS = {
    "tuned_decision_tree": "86b078dbd0bb7108db218eab537364994619b9d260a73548f2e1d41959c8503e",
    "real_median_baseline": "f375343c3cad8b10cdbbca4291b957f2b6a92d97f87abbe6371e121f06a3e939",
    "tuned_random_forest": "35306e6713241705bf8352e351eb5aa9c15156f2c15c7fd56705cc13ee69cc29",
    "tuned_svr": "a1688ecdc8a6bb6fb58afb2d460fda4df37e691247d65a35295d623ad7319c0a",
    "real_training_only_linear_regression": "567baaaea1b337c931d58c33e037b470bf58c9e8f3a389ec652035e588df8968",
    "tuned_xgboost": "d5beeceae8d56a214c53e2600c3ca98b1f07a24dfd12d0916e784504e9d27e57",
}


def load_checked(path, handoff, features, target):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if path.stem in PINS and digest != PINS[path.stem]:
        raise ValueError("Artifact fingerprint changed")
    if path.stem in {"tuned_xgboost", "tuned_decision_tree", "real_training_only_linear_regression"}:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if info["handoff"] != handoff or info.get("artifact_sha256", digest) != digest:
            raise ValueError("Artifact or handoff mismatch")
        if path.stem != "tuned_decision_tree":
            if info["features"] != features or info["target"] != target:
                raise ValueError("Schema mismatch")
        if path.stem == "tuned_xgboost" and info["selection_uses_final_test"]:
            raise ValueError("Invalid model selection")
        if path.stem == "tuned_decision_tree" and (
            info["artifact_sha256"] != digest or info["final_test_evaluated"]
            or info["training_rows"] != 4080
        ):
            raise ValueError("Invalid tree handoff")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(BytesIO(raw))
    if list(model.feature_names_in_) != features:
        raise ValueError("Unexpected model inputs")
    if path.stem == "tuned_decision_tree":
        from sklearn.tree import DecisionTreeRegressor
        from src.data.preprocessing import build_pipeline

        expected = build_pipeline(DecisionTreeRegressor(
            criterion="absolute_error", min_samples_leaf=2, random_state=42,
        ))
        from sklearn.base import clone
        if repr(clone(model)) != repr(expected):
            raise ValueError("Expected selected tree and approved preprocessing")
    return model


def compare(root, *, primary_predictions=None):
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))["data"]
    features, target = config["features"], config["target"]
    test = load_original_test(root)
    manifest, handoff = load_manifest_holdout(root, features, target)
    if handoff["train_rows"] != 4080 or len(manifest) != len(test):
        raise ValueError("Frozen split size changed")
    aligned = test.astype({"source_row": str}).set_index(KEYS).loc[manifest.index]
    for frame in (aligned, manifest):
        frame[features] = normalize_model_names(frame[features])
    pd.testing.assert_frame_equal(aligned[manifest.columns], manifest, check_dtype=False, check_index_type=False)
    reviewed = reviewed_holdout(test, root / REVIEW_PATH, expected_exclusions=REPORTED_EXCLUSIONS)
    rows = []
    for name, filename in ARTIFACTS:
        path = root / "models" / filename
        if not path.exists():
            rows.append(dict(model=name, cohort="both", status="Missing artifact"))
            continue
        model = load_checked(path, handoff, features, target)
        predictions = pd.Series(model.predict(test[features]), index=test.index)
        if primary_predictions is not None:
            primary_predictions[name] = predictions
        for i, (label, frame) in enumerate([("Primary", test), ("Sensitivity", reviewed)]):
            row = dict(model=name, cohort=label, status="Missing review flags")
            if frame is not None:
                row.update(regression_metrics(frame[target], predictions.loc[frame.index]))
                reference = REFERENCE[name][i]
                row["status"] = "No reference" if reference is None else "Matched"
                if reference is not None and round(row["mae_ils"], 2) != reference:
                    raise ValueError(f"{name} {label} MAE {row['mae_ils']} differs from {reference}")
            rows.append(row)
    return pd.DataFrame(rows)


def export(table, folder):
    table.to_csv(folder / "extended-evaluation.csv", index=False, lineterminator="\n")
    lines = ["# Asking price errors", "", "Errors are in ILS. Coverage and MAPE are percentages. "
             "Status compares MAE with the published value. See [method](../docs/extended-evaluation.md)."]
    columns = ["model", "rows", "percentage_error_rows", "mae_ils", "rmse_ils", "r2",
               "mape_percent", "median_ae_ils", "within_10_percent", "within_20_percent",
               "within_30_percent", "p90_ae_ils", "p95_ae_ils", "status"]
    for cohort in ("Primary", "Sensitivity"):
        lines.extend(["", f"## {cohort}", "",
                      "| Model | N | Positive N | MAE | RMSE | R² | MAPE | Median AE | ±10% | ±20% | ±30% | P90 | P95 | Status |",
                      "|---|" + "---:|" * 12 + "---|"])
        subset = table[table.cohort.isin([cohort, "both"])].reindex(columns=columns)
        for record in subset.itertuples(index=False, name=None):
            cells = ["—" if pd.isna(x) else x if isinstance(x, str) else
                     format(x, ",.0f" if i in (1, 2) else ".4f" if i == 5 else ",.2f")
                     for i, x in enumerate(record)]
            lines.append("| " + " | ".join(cells) + " |")
    (folder / "extended-evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    results = compare(root)
    export(results, root / "reports")
    print(results[["model", "cohort", "status"]].to_string(index=False))
