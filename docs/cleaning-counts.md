# Cleaning counts for the frozen data

The local merge and model reports give the source and intermediate counts. The cleaned v2 CSV and frozen manifest give the final counts.

| Stage | Team listings | Cars4Sale.ps | Total | Change from previous stage |
| --- | ---: | ---: | ---: | --- |
| Source rows | 2,504 | 3,889 | 6,393 | Original input counts. |
| Working rows | 2,504 | 3,817 | 6,321 | 72 Cars4Sale strong matches were set aside. |
| Initial modeling rows | 2,450 | 3,387 | 5,837 | 484 more rows were set aside by the vehicle-group and date rules. |
| Cleaned v2 | 2,448 | 3,386 | 5,834 | Three invalid prices were removed during review. |
| Frozen split | 2,444 | 3,384 | 5,828 | Six original training rows had an invalid price and no verified replacement. |

The 484 group and date exclusions include 362 rows linked to a held-out vehicle group and 122 later Cars4Sale rows with earlier team overlap. The 70/30 adjustment moved 446 team listings into the test partition and kept 5,828 listings overall.

| Source | Final train | Final test |
| --- | ---: | ---: |
| Team listings | 1,246 | 1,198 |
| Cars4Sale.ps | 2,834 | 550 |
| Total | 4,080 | 1,748 |

From the repository root, use the archived private results folder containing `merge_summary.json` and `model_data_report.json`, plus the three private split inputs.

```powershell
python -m scripts.data_cleaning.summarize_handoff "<private-results-folder>" data/processed/palestine_cars_model_cleaned_v2.csv data/splits/split_manifest_70_30.csv data/reference/training_price_exclusions.csv
```

The command validates the frozen split and prints counts by source. The private audit files hold listing-level details.
