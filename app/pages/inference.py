"""Run from the repository root with python -m app.pages.inference."""
import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import sys
import warnings

import joblib

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "tuned_svr.joblib"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_artifacts import PINS

DEFAULT_ESTIMATOR = "SVR"
ESTIMATORS = {
    DEFAULT_ESTIMATOR: "tuned_svr",
    "Linear Regression": "real_training_only_linear_regression",
    "Decision Tree": "tuned_decision_tree",
    "Random Forest": "tuned_random_forest",
    "XGBoost": "tuned_xgboost",
}

if __package__ == "app.pages":
    from ..demo_catalog import vehicle_catalog
else:
    from demo_catalog import vehicle_catalog


class CoverageWarning(UserWarning):
    pass


@lru_cache(maxsize=len(ESTIMATORS))
def _verified_pipeline(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("The model artifact does not match the approved version.")
    return joblib.load(BytesIO(raw))


def predict_price(make, model, model_year, fuel_type, *, estimator=DEFAULT_ESTIMATOR, on_warning=None):
    """Use only the verified team artifact and its embedded preprocessing."""
    if estimator not in ESTIMATORS:
        raise ValueError("Unknown prediction model.")
    stem = ESTIMATORS[estimator]
    path = MODEL if estimator == DEFAULT_ESTIMATOR else ROOT / "models" / f"{stem}.joblib"
    pipeline = _verified_pipeline(path.read_bytes(), PINS[stem])
    return _checked_price(pipeline, make, model, model_year, fuel_type, on_warning)


def predict_interval(make, model, model_year, fuel_type, *, on_warning=None):
    from src.conformal import bounds, verified

    pipeline, info = verified()
    price = _checked_price(pipeline, make, model, model_year, fuel_type, on_warning)
    return price, *bounds(price, info["q"])


def _checked_price(pipeline, make, model, model_year, fuel_type, on_warning):
    frame, messages = vehicle_catalog().validate(make, model, model_year, fuel_type)
    for message in messages:
        if on_warning is None:
            warnings.warn(message, CoverageWarning, stacklevel=2)
        else:
            on_warning(message)

    # The saved pipeline owns preprocessing; do not encode inputs separately.
    normalized = pipeline.named_steps["normalize_names"].transform(frame)
    preprocessing = pipeline.named_steps["preprocess"]
    category_pipeline = preprocessing.named_transformers_["categories"]
    encoder = category_pipeline.named_steps["encode"]

    for field, values in zip(["make", "model", "fuel_type"], encoder.categories_):
        if normalized.at[0, field] not in values:
            raise ValueError(f"Unsupported {field}.")

    price = float(pipeline.predict(frame)[0])
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid asking price.")

    return price


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate the asking price in ILS.")
    parser.add_argument("make")
    parser.add_argument("model")
    parser.add_argument("model_year", type=int)
    parser.add_argument("fuel_type")
    parser.add_argument("--estimator", choices=list(ESTIMATORS), default=DEFAULT_ESTIMATOR)
    args = parser.parse_args()

    try:
        print(predict_price(**vars(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
