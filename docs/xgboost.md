# PAL-15 XGBoost training

## Shared-code integration

The PAL-15 branch integrates `shared-training-evaluation` at `3bfac51`, including
its PAL-12/SVR history, grouped fold generator, normalization, training/tuning
entry points, tests and published RF/SVR report. The existing XGBoost factory,
example-only metadata and `run_smoke_test(root, model_name)` API are preserved.
Both `build_svr_pipeline()` and `build_xgboost_pipeline()` are available.
No market-data training, hyperparameter search or final evaluation was run as
part of this merge. The imported report is the team's report, not new XGBoost
measurements. No Streamlit/PAL-23 UI branch was imported.

## Run the shared smoke test

From the repository root in PowerShell, using the existing project environment:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --model xgboost
.\.venv\Scripts\python.exe -m src.training.train --smoke-test
.\.venv\Scripts\python.exe -m pytest -q
```

The command uses the ten example rows from PAL-12 (`531e81b`). The training median and XGBoost use the same five shuffled `KFold` splits with seed 42. The shared evaluator clones each estimator and fits it within each fold, including any learned preprocessing. After validation, the workflow fits XGBoost on the full example CSV and verifies a raw prediction from the reloaded pipeline.

An explicit `--model xgboost` retains the original example-only behavior. The
`--smoke-test` flag with no selected model checks baseline/RF/SVR/XGBoost together;
`--smoke-test --model xgboost` checks XGBoost and the baseline only.

The fixed baseline uses XGBoost 3.4.1 with `objective="reg:squarederror"`, `tree_method="hist"`, `n_estimators=100`, `n_jobs=1` and `random_state=42`. Other settings use the installed defaults. The regressor fits `asking_price_ils` directly.

| Model | Fold MAE (ILS) | Mean MAE (ILS) | Population std. dev. (ILS) |
| --- | --- | ---: | ---: |
| Training median | 16,500.00 · 13,500.00 · 19,500.00 · 12,000.00 · 9,500.00 | 14,200.00 | 3,487.12 |
| XGBoost | 15,579.08 · 6,221.21 · 8,426.09 · 4,964.79 · 21,999.91 | 11,438.22 | 6,432.60 |

These are smoke-test scores on example data. The shared evaluator returns MAE. The reloaded example pipeline predicted 50,811.27 ILS for the raw input below.

The command writes the complete pipeline to `models/smoke_test_xgboost.joblib` and the dataset, fold settings, scores, parameters, and package versions to `models/smoke_test_xgboost.json`. Both files are local and Git-ignored.

## Real-only training handoff

The local PAL-9 candidate files are `data/processed/palestine_cars_model_cleaned_v2.csv`, `data/splits/split_manifest_70_30.csv` and `data/reference/training_price_exclusions.csv`. The manifest joins to v2 on `(dataset_source, source_row)` and uses the column `vehicle_group` for the vehicle grouping contract. The local validation found 4,080 train rows, 1,748 test rows, zero vehicle groups in both partitions and six training exclusion keys. The manifest is the membership source in the local handoff. The embedded v2 `split` column differs for 446 retained rows.

The shared real-data entry point and PAL-16 fold generator are now present in
`src/training/train.py`. `load_local_split()` uses five shuffled `GroupKFold`
folds with seed 42, keeping `vehicle_group` values together. Preprocessing also
includes the upstream model-name alias normalization. The `model_io.py`
placeholder still has no functions; persistence follows the shared Joblib convention.

The upstream real-data contract expects `data/processed/palestine_cars_70_30.csv`
with its embedded `split` and optional `data/reference/listing_review_flags.csv`
for final-test exclusions. That is not the same file contract as the local
v2 + manifest + training-exclusions handoff described above. Do not rename files,
switch split sources, or silently drop exclusion rules to make the command run.
Those contracts must be aligned before market-data training. Identical seed/group
settings alone do not guarantee identical folds if row membership/order differs.

After contract alignment and authorization for final evaluation, the shared
real-data entry point can select XGBoost with:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --real-data --model xgboost
```

This command performs grouped validation **and final-test scoring**, so it was
not run during integration. No arguments retain the upstream real-data default,
now including XGBoost. Use `--smoke-test` for safe example-only checks.

The initial real-only comparison calls the shared evaluator on the approved training rows and folds for both XGBoost and the training median. Record the dataset and split versions, per-fold MAE in ILS, mean and variability, and RMSE and R² when the shared evaluator supports them. Record any parameters chosen using training-fold validation and use the team's evaluation procedure once the selected pipeline is frozen. PAL-15 has not yet produced a fitted real-data pipeline, validation report or final-test result. The existing metadata writer records smoke runs only.

## PAL-24 inference

Load the trusted pipeline once from the agreed private model location. Pass a one-row raw DataFrame and display the returned float in ILS. The example below uses the smoke artifact to demonstrate the call. PAL-24 can use the same call with the approved real-data pipeline after handoff.

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/smoke_test_xgboost.joblib")
vehicle = pd.DataFrame([{
    "make": "Toyota",
    "model": "Corolla",
    "model_year": 2018,
    "fuel_type": "Petrol",
}])
asking_price_ils = float(pipeline.predict(vehicle)[0])
```
