"""Load manifest training rows and separate holdout scoring cohorts."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd


KEYS = ["dataset_source", "source_row"]
LISTING_KEYS = KEYS
GROUP = "vehicle_group"
REVIEW_PATH = Path("data/reference/listing_review_flags.csv")
DATA_PATH = "data/processed/palestine_cars_model_cleaned_v2.csv"
SPLIT_PATH = "data/splits/split_manifest_70_30.csv"
EXCLUSIONS_PATH = "data/reference/training_price_exclusions.csv"


def _read_handoff_file(root, path, columns):
    raw = (root / path).read_bytes()
    frame = pd.read_csv(BytesIO(raw), dtype=dict.fromkeys(KEYS + [GROUP, "split"], "string"))
    missing = sorted(set(columns + KEYS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    if frame[KEYS].isna().any().any() or frame[KEYS].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError(f"{path} contains missing listing keys.")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{path} contains duplicate listing keys.")
    return frame.set_index(KEYS), sha256(raw).hexdigest()


def _load_manifest(root, features, target, include_test=False):
    """Validate the frozen handoff; expose holdout values only when requested."""
    cars, data_hash = _read_handoff_file(root, DATA_PATH, [*features, target, GROUP, "split"])
    manifest, manifest_hash = _read_handoff_file(root, SPLIT_PATH, [GROUP, "split"])
    exclusions, exclusions_hash = _read_handoff_file(root, EXCLUSIONS_PATH, ["reason"])
    for name, frame in (("Cleaned data", cars), ("Split manifest", manifest)):
        if frame["split"].isna().any() or set(frame["split"]) != {"train", "test"}:
            raise ValueError(f"{name} must contain valid train/test labels and both partitions.")
        if frame[GROUP].isna().any() or frame[GROUP].str.strip().eq("").any():
            raise ValueError(f"{name} contains missing vehicle groups.")

    if not manifest.index.isin(cars.index).all():
        raise ValueError("The split manifest contains unknown listing keys.")
    if not exclusions.index.isin(cars.index).all():
        raise ValueError("Training exclusions contain unknown listing keys.")
    if not cars.loc[exclusions.index, "split"].eq("train").all():
        raise ValueError("Each exclusion must identify a row in the original training partition.")
    if exclusions.index.isin(manifest.index).any():
        raise ValueError("The frozen manifest must already omit all training exclusion keys.")
    if not cars.index.difference(manifest.index).isin(exclusions.index).all():
        raise ValueError("Cleaned data contain listings missing from both the manifest and exclusions.")

    aligned = cars.loc[manifest.index]
    if not aligned[GROUP].eq(manifest[GROUP]).all():
        raise ValueError("Vehicle groups differ between the cleaned data and split manifest.")
    is_train = manifest["split"].eq("train")
    train_groups = manifest.loc[is_train, GROUP]
    test_groups = manifest.loc[~is_train, GROUP]
    if set(train_groups) & set(test_groups):
        raise ValueError("A vehicle group occurs on both sides of the holdout.")

    train = aligned.loc[is_train, [*features, target, GROUP]]
    provenance = {
        "dataset": {"path": DATA_PATH, "version": "v2", "sha256": data_hash},
        "split_manifest": {"path": SPLIT_PATH, "sha256": manifest_hash},
        "training_exclusions": {
            "path": EXCLUSIONS_PATH, "sha256": exclusions_hash, "rows": len(exclusions),
        },
        "listing_key": KEYS,
        "group_column": GROUP,
        "row_order": "split manifest file order",
        "cleaned_rows": len(cars),
        "train_rows": len(train),
        "test_rows": len(test_groups),
        "embedded_split_disagreements": int(aligned["split"].ne(manifest["split"]).sum()),
    }
    if include_test:
        test = aligned.loc[~is_train, [*features, target, GROUP]]
        return train, test, provenance
    return train, provenance


def load_manifest_training(root, features, target):
    """Return manifest-ordered training rows and aggregate handoff provenance."""
    return _load_manifest(root, features, target)


def load_manifest_holdout(root, features, target):
    """Return the original, unreviewed holdout for scoring a frozen model."""
    _, test, provenance = _load_manifest(root, features, target, include_test=True)
    return test, provenance
def load_holdout_split(root):
    cars = pd.read_csv(root / "data/processed/palestine_cars_70_30.csv")
    if (cars[GROUP].isna().any() or cars["split"].isna().any()
            or set(cars["split"]) != {"train", "test"}):
        raise ValueError("Each row needs a vehicle group and a train/test assignment.")
    train = cars.loc[cars["split"].eq("train")]
    test = cars.loc[cars["split"].eq("test")]
    if set(train[GROUP]) & set(test[GROUP]):
        raise ValueError("A vehicle group occurs on both sides of the holdout.")
    return train, test


def reviewed_holdout(test, review_path, *, expected_exclusions=None):
    """Return the reviewed test rows, or None if the review file is absent."""
    if not review_path.exists():
        return None
    reviews = pd.read_csv(review_path)
    excluded = reviews.loc[reviews["status"].eq("excluded_from_final_evaluation")]
    excluded_keys = pd.MultiIndex.from_frame(excluded[LISTING_KEYS])
    test_keys = pd.MultiIndex.from_frame(test[LISTING_KEYS])
    if not excluded_keys.is_unique or not excluded_keys.isin(test_keys).all():
        raise ValueError("Each evaluation exclusion must identify a unique test listing.")
    remove = test_keys.isin(excluded_keys)
    if remove.sum() != len(excluded_keys):
        raise ValueError("An evaluation exclusion matched multiple test rows.")
    if expected_exclusions is not None and list(excluded_keys) != expected_exclusions:
        raise ValueError(f"Expected the reported test exclusions {expected_exclusions}.")
    return test.loc[~remove]
