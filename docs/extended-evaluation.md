# Extended holdout evaluation

Run `python -m src.evaluation.extended` from the project root with the private frozen inputs described in the README. The command writes [Markdown](../reports/extended-evaluation.md) and [CSV](../reports/extended-evaluation.csv) aggregates. It never fits a model. Use grouped validation for selection. SVR remains the application model.

The primary cohort contains all 1,748 original listings. The sensitivity check reuses the same predictions after the documented installment-ad exclusion (1,747 rows). Missing review flags leave sensitivity scores unavailable. The evaluator aligns the two data sources by listing key and checks features, groups and prices. The 20 differing model names agree after the shared alias normalization.

## Reading the results

- MAE averages absolute errors in ILS. Median AE gives the middle absolute error. Lower is better for both.
- RMSE takes the square root of the mean squared error in ILS squared. Large misses increase it more than they increase MAE.
- R² equals one minus squared residuals summed and divided by the sum of squared deviations from the cohort mean. One is perfect, zero matches predicting that mean, and negative values are worse. Constant targets and single rows have no defined R².
- MAPE averages absolute errors divided by the actual asking price, expressed as percentages. Small asking prices can dominate it. CSV also retains median APE for compatibility.
- Coverage measures the percentage of predictions with absolute percentage error at or below 10%, 20% or 30%. Higher is better. Only positive actual prices count toward these percentages and MAPE. With none, percentage metrics are unavailable. Zero prices still contribute to all other metrics.
- P90 and P95 use linearly interpolated percentiles of absolute errors in ILS. Roughly 5% of SVR predictions miss by more than 40,380 ILS on the original holdout. XGBoost has a slightly lower P90 despite higher MAE.

## Artifact checks

Use only trusted team joblib files under models/. A matching sidecar alone cannot establish trust. The evaluator pins the six binaries by SHA-256. SVR matches the application digest. XGBoost matches its tuning metadata. Linear Regression and XGBoost came from a prior project review copy with matching handoff hashes. Linear Regression, Random Forest and the baseline have local snapshot pins without independent original binary checksums. The baseline predicts the verified training median of 60,000 ILS. Except for the tuned tree, primary and sensitivity MAEs match [PAL-20](../reports/final-model-evaluation.md) to the cent. A mismatch stops export for investigation.

We rebuilt the missing tree with `python -m src.training.tune_linear_tree --save-tree` on the frozen 4,080 rows. Its five-fold MAE reproduced 13,279.26 ILS. The reviewed MAE of 14,696.32 ILS has no prior reference. The expected tree has unrestricted depth and minimum leaf size two. Its [historical primary MAE](linear-and-tree.md) is 14,769.69 ILS. The fixed depth-12 tree scored 15,807.02 and the later 4,068-row selected tree scored 14,480.27. Neither is interchangeable with this fit. Missing artifacts leave blank scores.
