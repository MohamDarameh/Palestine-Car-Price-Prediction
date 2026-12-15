import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.apply_frozen_split import make_modeling_data


def stages(folder, cleaned, manifest, exclusions):
    merge = json.loads((folder / "merge_summary.json").read_text(encoding="utf-8"))
    report = json.loads((folder / "model_data_report.json").read_text(encoding="utf-8"))
    final = make_modeling_data(cleaned, manifest, exclusions)
    source = "dataset_source"
    original = pd.Series({
        "previous_local": merge["previous_rows_read"],
        "Cars4Sale.ps": merge["cars4sale_rows_read"],
    })
    table = pd.DataFrame({
        "Source rows": original,
        "Working rows": pd.Series(merge["working_rows_by_source"]),
        "Initial modeling rows": pd.DataFrame(report["counts_by_split_and_source"]).sum(axis=1),
        "Cleaned v2": pd.read_csv(cleaned, usecols=[source])[source].value_counts(),
        "Frozen train": final.loc[final["split"].eq("train"), source].value_counts(),
        "Frozen test": final.loc[final["split"].eq("test"), source].value_counts(),
    }).fillna(0).astype(int)
    table["Frozen total"] = table["Frozen train"] + table["Frozen test"]
    ordered = table.drop(columns=["Frozen train", "Frozen test"])
    if ordered.diff(axis=1).iloc[:, 1:].gt(0).any().any():
        raise ValueError("Stage counts must reconcile from source to frozen split.")
    table.loc["Total"] = table.sum()
    return table


def main():
    parser = argparse.ArgumentParser(description="Show aggregate listing counts from the local data handoff.")
    parser.add_argument("audit_folder", type=Path)
    parser.add_argument("cleaned_v2", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("exclusions", type=Path)
    args = parser.parse_args()
    print(stages(args.audit_folder, args.cleaned_v2, args.manifest, args.exclusions).to_string())


if __name__ == "__main__":
    main()
