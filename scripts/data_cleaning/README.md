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
