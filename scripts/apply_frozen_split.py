import argparse
from pathlib import Path

import pandas as pd


def make_modeling_data(data_path, manifest_path, exclusions_path):
    keys = ["dataset_source", "source_row"]
    types = {key: "string" for key in keys}
    data = pd.read_csv(data_path, dtype=types)
    manifest = pd.read_csv(manifest_path, dtype=types)
    exclusions = pd.read_csv(exclusions_path, dtype=types)

    for name, table in (("data", data), ("manifest", manifest), ("exclusions", exclusions)):
        if table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError(f"{name} has a missing or duplicate listing key")

    if not data["split"].isin(["train", "test"]).all():
        raise ValueError("The source CSV has an invalid split value")
    if not manifest["split"].isin(["train", "test"]).all():
        raise ValueError("The manifest has an invalid split value")
    if data["vehicle_group"].isna().any() or manifest["vehicle_group"].isna().any():
        raise ValueError("A vehicle group is missing")

    excluded = pd.MultiIndex.from_frame(exclusions[keys])
    source_keys = pd.MultiIndex.from_frame(data[keys])
    remove = source_keys.isin(excluded)
    if len(exclusions) != 6 or int(remove.sum()) != 6 or not data.loc[remove, "split"].eq("train").all():
        raise ValueError("All six exclusions must match original training rows")

    kept = data.loc[~remove].rename(columns={"split": "old_split"})
    joined = kept.merge(manifest[keys + ["vehicle_group", "split"]], on=keys, how="outer",
                        validate="one_to_one", suffixes=("", "_manifest"), indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("The manifest and retained rows do not match")
    if not joined["vehicle_group"].eq(joined["vehicle_group_manifest"]).all():
        raise ValueError("The manifest contains a different vehicle group")
    if not joined.loc[joined["old_split"].eq("test"), "split"].eq("test").all():
        raise ValueError("An original test row moved to training")
    company = joined["dataset_source"].eq("Cars4Sale.ps")
    if not joined.loc[company, "split"].eq(joined.loc[company, "old_split"]).all():
        raise ValueError("The Cars4Sale split changed")
    if (joined.groupby("vehicle_group")["split"].nunique() > 1).any():
        raise ValueError("A vehicle group crosses the train/test boundary")
    if joined["split"].value_counts().to_dict() != {"train": 4080, "test": 1748}:
        raise ValueError("Unexpected final split counts")
    ordered = joined.set_index(keys).loc[pd.MultiIndex.from_frame(manifest[keys])].reset_index()
    return ordered[data.columns]


def main():
    parser = argparse.ArgumentParser(description="Apply the frozen 70/30 split and price exclusions.")
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("exclusions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = make_modeling_data(args.data, args.manifest, args.exclusions)
    result.to_csv(args.output, index=False, mode="x")
    print("Training: 4080 | Testing: 1748 | Total: 5828")


if __name__ == "__main__":
    main()
