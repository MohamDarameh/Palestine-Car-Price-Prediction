# Clean the car listings

The scripts bring together the team's listings and the Cars4Sale archive. They standardize vehicle names, model year, fuel type and asking price in ILS. Listings with missing or invalid required values go into a review file. We remove strong duplicates and keep possible repeats in the same split where the source dates allow it. Mileage helps check repeats when available.

Cars4Sale listings from December 2025 through September 2026 are used for training. October and November 2026 are held out. The team's original test listings stay held out.

## Row counts

| Stage | Listings |
| --- | ---: |
| Cleaned v2 used for modeling | 5,834 |
| Original training listings removed by the price review | 6 |
| Final training and test data | 5,828 |

The last line comes from the frozen split handoff in PAL-9. The local audit reports show which records need review and why. Keep those reports with the private input files.

## Run locally

Run this from the repository root with the original ZIP and the team's approved CSV. Use a new output folder outside the repository.

```powershell
python scripts/data_cleaning/merge_local.py "<private-folder>/Cars4Sale.zip" --old "<private-folder>/Palestine_Used_Cars_Real_Ready.csv" --out "<private-folder>/private_results" --prepare-model
```

`palestine_cars_model.csv` contains the cleaned listings. Check `model_data_report.json` for the row counts by source and split. To audit the cleaned listings separately, run the following command.

```powershell
python scripts/data_cleaning/audit_car_data.py "<private-folder>/private_results/palestine_cars_model.csv" --out "<private-folder>/audit"
```

Check the audit summary and review files in the private output folder. The four model inputs are `make`, `model`, `model_year` and `fuel_type`. The target is the advertised asking price. Keep the source files and row-level outputs in private team storage.

See the [full count audit](../../docs/cleaning-counts.md) for the inputs, exclusions by stage, and the command that prints the final counts by source.

## Review large price gaps

Run this after applying the frozen split. Use the same two private sources that went into the merge. `--old` accepts the team CSV or a ZIP containing it. If the frozen handoff files are stored outside this checkout, add `--data-root` with the folder containing the private `data` directory.

```powershell
python -m scripts.data_cleaning.review_prices --old "<private-folder>/Palestine_Used_Cars_Real_Ready.csv" --licensed "<private-folder>/Cars4Sale.zip" --out "<private-folder>/price-review"
```

The review checks each price against its source export and compares it with distinct training vehicle groups of the same make, model, fuel and similar year. When similar cars are scarce, the review requires a much larger gap from every comparison price. Same-source and similar-mileage listings help check whether an unusual price is plausible.

The separate reviewed CSV has 4,068 train and 1,739 test listings. We set aside 12 severe training outliers. In the reviewed test we set aside seven severe outliers, a likely placeholder and a documented installment ad. The original split and the prices of all retained listings are preserved. Weak flags and listings with too few comparisons are recorded in the private audit.

The output folder contains the reviewed CSV, a private row-level audit and aggregate results. Add `--compare-models` to rerun grouped validation and compare error on the same original holdout. The additional reviewed-test scores are sensitivity checks. Keep both CSVs in private storage.
