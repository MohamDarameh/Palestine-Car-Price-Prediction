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

## Train on real listings

```powershell
.\.venv\Scripts\python.exe -m src.training.train --real-data --model xgboost
```

The PAL-9 handoff notebook `data/reference/01_Apply_Training_Exclusions.ipynb`
exports `data/splits/split_manifest_70_30.csv` as the final membership list. It
records the six training-only exclusions from
`data/reference/training_price_exclusions.csv` and the group-level transfer that
brought the holdout to 30%. The embedded split in
`data/processed/palestine_cars_model_cleaned_v2.csv` precedes that transfer and
differs on 446 retained rows.

The loader validates a one-to-one join on `(dataset_source, source_row)` and
keeps training rows in manifest file order. The six exclusions were already
omitted from the manifest, and each exclusion key matched an original v2 training
row. All 5,834 v2 rows were accounted for. The manifest contains 4,080 training
and 1,748 held-out rows, with no `vehicle_group` spanning both partitions.

The shared splitter uses five shuffled `GroupKFold` folds with seed 42. The
validation sizes and median-baseline MAE match the
[PAL-16 report](../reports/final-model-evaluation.md#grouped-validation-results-pal-16)
in all five folds at the report's precision. Listing-level fold assignments
were unavailable, so exact membership equivalence remains unverified. The
comparison uses the fixed XGBoost parameters above without tuning. The shared
evaluator reports MAE in ILS.

| Fold | Validation rows | Median baseline MAE (ILS) | XGBoost MAE (ILS) |
| --- | ---: | ---: | ---: |
| 1 | 808 | 30,893.90 | 12,595.49 |
| 2 | 816 | 33,123.99 | 11,068.72 |
| 3 | 831 | 31,423.34 | 11,391.86 |
| 4 | 810 | 32,573.31 | 12,138.78 |
| 5 | 815 | 31,297.85 | 10,669.09 |
| Unweighted mean | | 31,862.48 | 11,572.79 |
| Population standard deviation across folds | | 842.20 | 702.81 |

The command refits the full XGBoost pipeline on the 4,080 training rows and
saves `models/real_training_only_xgboost.joblib` and
`models/real_training_only_xgboost.json`. The metadata includes input SHA-256
hashes, exclusion counts, grouping and fold settings, validation metrics,
parameters and package versions. Both artifacts are Git-ignored. The example
below returned 111,513.25 ILS before and after reload.

The initial manifest XGBoost run was training-only. The later tuning and
original-holdout evaluation are documented below. Shared training and tuning
remain separate from final scoring (PAL-18). Running src.training.train without
arguments trains the median baseline, Random Forest and SVR on the combined
CSV. Use the manifest command above for real XGBoost training and the separate
src.training.tune_xgboost --final-test command below for its frozen-model scoring.

## PAL-24 inference

Load the trusted pipeline once from the approved private model location. Pass a
one-row raw DataFrame and display the returned float in ILS. This artifact is
labelled as the original fixed-parameter training-only baseline. The later
`models/tuned_xgboost.joblib` uses the same raw-input interface; use it only
after the team agrees on the model for PAL-24.

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/real_training_only_xgboost.joblib")
vehicle = pd.DataFrame([{
    "make": "Toyota",
    "model": "Corolla",
    "model_year": 2018,
    "fuel_type": "Petrol",
}])
asking_price_ils = float(pipeline.predict(vehicle)[0])
```

## XGBoost tuning and separate original-holdout scoring

From the repository root, on a fresh experiment without an existing final-score
file:

```powershell
.\.venv\Scripts\python.exe -m src.training.tune_xgboost
.\.venv\Scripts\python.exe -m src.training.tune_xgboost --final-test
```

The first command uses the existing shared `GridSearchCV`/grouped-MAE approach
with 25 predeclared candidates (including the fixed baseline). It only returns
training data from the manifest loader. It refits the selected pipeline on all
4,080 training rows, checks save/reload inference, and saves its SHA-256 and
selection metadata before any test prediction. OOF diagnostics are computed
with models fitted on the other four folds, but reuse selection folds and must
not be described as nested CV or independent final evaluation.

The second command loads that frozen model without fitting, validates data and
artifact hashes, and scores all 1,748 original holdout listings. It does not
guess the missing reviewed-test exclusion. Once the final-score file exists,
both repeated scoring and retuning this experiment are refused. Do not delete
the score file to continue optimizing on the holdout.

On 2026-12-13, default-to-tuned grouped CV MAE changed from 11,572.79 to
11,393.33 ILS. Original holdout MAE was 12,968.66 ILS, RMSE 25,952.76 ILS,
R² 0.7598, MAPE 26.81%, and median APE 12.28%. These scores cannot be directly
ranked against the team's post-review 1,747-row scores.

See [the full tuning/evaluation report](../reports/xgboost-evaluation.md) for
fold scores, limitations and the private artifact list. All listing-level CSVs
and fitted models remain under Git-ignored `models/`. No RF/SVR results or model
selection metadata were changed.
