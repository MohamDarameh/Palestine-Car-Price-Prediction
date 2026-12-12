"""Load the team's preassigned training and test listings."""

from pathlib import Path

import pandas as pd


LISTING_KEYS = ["dataset_source", "source_row"]
REVIEW_PATH = Path("data/reference/listing_review_flags.csv")


def load_holdout_split(root):
    cars = pd.read_csv(root / "data/processed/palestine_cars_70_30.csv")
    if (cars["vehicle_group"].isna().any() or cars["split"].isna().any()
            or set(cars["split"]) != {"train", "test"}):
        raise ValueError("Each row needs a vehicle group and a train/test assignment.")
    train = cars.loc[cars["split"].eq("train")]
    test = cars.loc[cars["split"].eq("test")]
    if set(train["vehicle_group"]) & set(test["vehicle_group"]):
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
