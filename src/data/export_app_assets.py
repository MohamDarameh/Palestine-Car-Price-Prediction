"""Export a local, allowlisted deployment bundle without original listing records."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocessing import normalize_model_names
from src.data.data_loader import load_manifest_training
from src.deployment_assets import BUNDLE, CATALOG, EXPLORATION, FEATURES, catalog_counts, validate_exploration
from src.model_artifacts import PINS

ROOT = Path(__file__).resolve().parents[2]
TARGET = "asking_price_ils"
MODEL_STEMS = ("tuned_svr", "real_training_only_linear_regression", "tuned_decision_tree",
               "tuned_random_forest", "tuned_xgboost")


def build_references(train, provenance):
    """Explicit permitted fields prevent extra source columns entering the export."""
    source_hashes = {name: provenance[name]["sha256"]
                     for name in ("dataset", "split_manifest", "training_exclusions")}
    common = {"schema_version": 1, "partition": "train", "train_rows": len(train),
              "source_hashes": source_hashes}
    normalized = normalize_model_names(train[FEATURES])
    if normalized.empty or normalized.isna().any().any():
        raise ValueError("Incomplete training catalog")
    counts = normalized.groupby(FEATURES).size()
    reference = {**common, "kind": "vehicle_catalog", "counts": [
        dict(zip([*FEATURES, "count"], [*key[:2], int(key[2]), key[3], int(count)]))
        for key, count in sorted(counts.items())
    ]}
    rows = train[[*FEATURES, TARGET]].copy()
    numeric = pd.to_numeric(rows[TARGET], errors="coerce")
    rows[TARGET] = numeric.where(np.isfinite(numeric) & numeric.gt(0))
    prices = rows[TARGET].dropna()
    stats = {name: (float(getattr(prices, name)()) if not prices.empty else None)
             for name in ("mean", "median", "min", "max")}
    histogram = []
    if not prices.empty:
        counts, edges = np.histogram(prices, bins=12)
        histogram = [{"low": float(low), "high": float(high), "count": int(count)}
                     for low, high, count in zip(edges[:-1], edges[1:], counts)]
    years = pd.to_numeric(rows["model_year"], errors="coerce")
    rows["model_year"] = years.where(np.isfinite(years) & years.eq(years.round()))
    by_year = rows.groupby("model_year")[TARGET].agg(["count", "median"])
    by_year = by_year.loc[by_year["count"].ge(20)]
    exploration = {**common, "kind": "exploration", "feature_count": len(FEATURES),
        "prices": {"valid_count": len(prices), **stats},
        "missing": {name: int(value) for name, value in rows.isna().sum().items()},
        "histogram": histogram,
        "manufacturers": [{"make": str(name), "count": int(count)}
                          for name, count in rows["make"].value_counts().items()],
        "fuels": [{"fuel_type": str(name), "count": int(count)}
                  for name, count in rows["fuel_type"].value_counts().items()],
        "by_year": [{"model_year": int(year), "count": int(row["count"]), "median": float(row["median"])}
                    for year, row in by_year.iterrows()],
    }
    catalog_counts(reference)
    validate_exploration(exploration)
    return reference, exploration


def export_bundle(root, output, *, include_models=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    # A fresh directory ensures previous, unapproved files never enter the handoff.
    if output.exists():
        raise ValueError("Output already exists; choose a new output path to preserve prior work.")
    train, provenance = load_manifest_training(root, FEATURES, TARGET)
    catalog, exploration = build_references(train, provenance)
    contents = {CATALOG: json.dumps(catalog, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                EXPLORATION: json.dumps(exploration, ensure_ascii=False, allow_nan=False).encode("utf-8")}
    if include_models:
        for stem in MODEL_STEMS:
            raw = (root / "models" / f"{stem}.joblib").read_bytes()
            if sha256(raw).hexdigest() != PINS[stem]:
                raise ValueError(f"Unapproved model: {stem}")
            contents[f"models/{stem}.joblib"] = raw
        from src.conformal import PIN
        optional = [root / "models" / name for name in ("conformal_v1.joblib", "conformal_v1.json")]
        if all(path.is_file() for path in optional):
            metadata = optional[1].read_bytes()
            if sha256(metadata).hexdigest() != PIN:
                raise ValueError("Unapproved experimental interval metadata")
            model_digest = json.loads(metadata)["model_hash"]
            for path in optional:
                raw = path.read_bytes()
                if path.suffix == ".joblib" and sha256(raw).hexdigest() != model_digest:
                    raise ValueError("Unapproved experimental interval model")
                contents[f"models/{path.name}"] = raw
    manifest = {"schema_version": 1, "files": {
        name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
        for name, raw in contents.items()
    }}
    output.mkdir(parents=True)
    for name, raw in contents.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw_manifest = json.dumps(manifest, indent=2).encode("utf-8")
    (output / "manifest.json").write_bytes(raw_manifest)
    return manifest, sha256(raw_manifest).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / BUNDLE)
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    manifest, digest = export_bundle(ROOT, args.output, include_models=not args.references_only)
    print(f"Exported {len(manifest['files'])} allowlisted files to {args.output}")
    print(f"Manifest SHA256: {digest}")


if __name__ == "__main__":
    main()
