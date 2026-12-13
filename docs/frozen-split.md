# Apply the frozen train and test split

Use the team's approved private files. The cleaned v2 CSV, split manifest and price-exclusion list are matched on `dataset_source` and `source_row`. The `vehicle_group` column keeps repeat listings for the same vehicle together.

```powershell
python scripts/apply_frozen_split.py data/processed/palestine_cars_model_cleaned_v2.csv data/splits/split_manifest_70_30.csv data/reference/training_price_exclusions.csv data/processed/palestine_cars_70_30.csv
```

The manifest removes six original training listings and moves 446 retained listings from the earlier training split to reach a 30% holdout. The script checks that the original test listings remain in test, the Cars4Sale split is unchanged, and vehicle groups do not cross the split. The output contains 4,080 training listings and 1,748 test listings. Use a new output path if the CSV already exists.

Pass the four raw features to the shared PAL-12 pipeline. Fit imputation, one-hot encoding and year scaling inside each training fold, with folds grouped by `vehicle_group`.
