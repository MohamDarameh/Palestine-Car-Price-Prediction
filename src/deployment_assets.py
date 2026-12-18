"""Versioned application references containing aggregates, never listing records."""

from functools import lru_cache
import json
import math
from pathlib import Path

BUNDLE = "deployment_bundle"
CATALOG = "references/vehicle_catalog.json"
EXPLORATION = "references/exploration.json"
FEATURES = ["make", "model", "model_year", "fuel_type"]


def bundle_path(root, relative):
    return Path(root) / BUNDLE / relative


def model_path(root, filename):
    local = Path(root) / "models" / filename
    return local if local.is_file() else bundle_path(root, "models/" + filename)


@lru_cache(maxsize=8)
def _decode(raw, kind):
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("kind") != kind:
        raise ValueError("Unsupported application reference schema")
    if value.get("partition") != "train":
        raise ValueError("Application references must use training data only")
    return value


def load_reference(path, kind):
    # Content-keyed caching: replacing a file is visible immediately.
    return _decode(Path(path).read_bytes(), kind)


def catalog_counts(payload):
    if set(payload) != {"schema_version", "kind", "partition", "train_rows", "counts", "source_hashes"}:
        raise ValueError("Unexpected catalog fields")
    counts = {}
    for row in payload["counts"]:
        if not isinstance(row, dict) or set(row) != {*FEATURES, "count"}:
            raise ValueError("Invalid catalog entry")
        make, model, year, fuel = (row[field] for field in FEATURES)
        count = row["count"]
        if (not all(isinstance(v, str) and v.strip() and v.isprintable() for v in (make, model, fuel))
                or type(year) is not int or not 1 <= year <= 9999
                or type(count) is not int or count < 1):
            raise ValueError("Invalid catalog value")
        key = make, model, year, fuel
        if key in counts:
            raise ValueError("Duplicate catalog configuration")
        counts[key] = count
    if not counts or type(payload["train_rows"]) is not int or sum(counts.values()) != payload["train_rows"]:
        raise ValueError("Catalog counts do not match the training total")
    return counts


def validate_exploration(payload):
    expected = {"schema_version", "kind", "partition", "train_rows", "feature_count", "prices",
                "missing", "histogram", "manufacturers", "fuels", "by_year", "source_hashes"}
    if set(payload) != expected or payload["feature_count"] != len(FEATURES):
        raise ValueError("Invalid exploration fields")
    total = payload["train_rows"]
    if type(total) is not int or total < 1:
        raise ValueError("Invalid training total")
    prices = payload["prices"]
    if set(prices) != {"valid_count", "mean", "median", "min", "max"}:
        raise ValueError("Invalid price summary")
    if type(prices["valid_count"]) is not int or not 0 <= prices["valid_count"] <= total:
        raise ValueError("Invalid valid-price count")
    for field in ("mean", "median", "min", "max"):
        v = prices[field]
        if prices["valid_count"] == 0:
            if v is not None:
                raise ValueError("Empty price summary must contain null statistics")
        elif type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError("Invalid price statistic")
    if set(payload["missing"]) != {*FEATURES, "asking_price_ils"} or any(
        type(v) is not int or not 0 <= v <= total for v in payload["missing"].values()
    ):
        raise ValueError("Invalid missing-value counts")
    for field, keys in (("histogram", {"low", "high", "count"}),
                        ("manufacturers", {"make", "count"}), ("fuels", {"fuel_type", "count"}),
                        ("by_year", {"model_year", "count", "median"})):
        if not isinstance(payload[field], list):
            raise ValueError("Invalid aggregate list")
        for row in payload[field]:
            if not isinstance(row, dict) or set(row) != keys or type(row["count"]) is not int or not 0 <= row["count"] <= total:
                raise ValueError("Invalid aggregate entry")
            for key, value in row.items():
                if key in ("make", "fuel_type"):
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError("Invalid category")
                elif type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Invalid numeric aggregate")
            if field == "histogram" and row["low"] >= row["high"]:
                raise ValueError("Invalid histogram range")
            if field == "by_year" and (row["count"] < 20 or type(row["model_year"]) is not int or row["median"] <= 0):
                raise ValueError("Invalid year summary")
    if sum(row["count"] for row in payload["histogram"]) != prices["valid_count"]:
        raise ValueError("Histogram does not match the valid-price count")
    return payload
