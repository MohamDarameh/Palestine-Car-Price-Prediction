"""Run from the repository root with python -m app.pages.inference."""
import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path

import joblib
import pandas as pd

from src.data.vehicle_reference import validate_vehicle


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "tuned_svr.joblib"
DIGEST = "a1688ecdc8a6bb6fb58afb2d460fda4df37e691247d65a35295d623ad7319c0a"
FEATURES = ["make", "model", "model_year", "fuel_type"]

@lru_cache(maxsize=2)
def _verified_pipeline(path, modified_ns, size, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("The SVR artifact does not match the approved version.")
    return joblib.load(BytesIO(raw))


def predict_price(make, model, model_year, fuel_type):
    """Use only the verified team artifact and its embedded preprocessing."""
    stat = MODEL.stat()
    pipeline = _verified_pipeline(str(MODEL), stat.st_mtime_ns, stat.st_size, DIGEST)
    fuel = fuel_type.strip().lower()
    if not make.strip() or not model.strip() or not 1980 <= model_year <= 2026:
        raise ValueError("Invalid vehicle specifications.")
    validate_vehicle(make, model, model_year, fuel)
    frame = pd.DataFrame([[make, model, model_year, fuel]], columns=FEATURES)
    normalized = pipeline.named_steps["normalize_names"].transform(frame)
    encoder = pipeline.named_steps["preprocess"].named_transformers_["categories"].named_steps["encode"]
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
    args = parser.parse_args()
    try:
        print(predict_price(**vars(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
