# Palestine Car Price Prediction

A three-student Machine Learning project at An-Najah National University (10672311, Fall 2026). The goal is to estimate the advertised asking price of a used car in the Palestinian market from details a user can supply. The target is `asking_price_ils`, the advertised price in Israeli shekels. Training and prediction use four inputs: `make`, `model`, `model_year` (year of manufacture), and `fuel_type`. Mileage is excluded.

## Status and objectives

The shared training pipeline compares a median baseline, Random Forest and SVR on the private team split. See [the evaluation report](reports/final-model-evaluation.md) for fold scores, selected settings and test results.

PAL-15 trains XGBoost on the frozen PAL-9 training partition using the shared
preprocessing and evaluation workflow. Its grouped validation results and
artifact paths are in the [XGBoost guide](docs/xgboost.md).

The Arabic Streamlit app compares five regressors and a median baseline. On the prediction page, select a regressor and submit the vehicle to estimate its asking price in ILS. The default is tuned SVR, which had the lowest grouped validation MAE (10,286.46 ILS). See the [model handoff and verification](docs/streamlit-artifacts.md). The data page uses the private split CSV at `data/processed/palestine_cars_70_30.csv` to show training prices, fuel counts, and prices by year.

1. Establish how accurately a training-set median predicts prices on held-out real listings. Use mean absolute error (MAE) to express the average error in shekels.
2. Compare five regressors using the same splits of real listings.
3. Deliver a Streamlit interface for exploring data, comparing results and estimating the asking price of one vehicle.

## Train on the local 70/30 data

```powershell
.\.venv\Scripts\python.exe -m src.training.train --real-data --model xgboost
```

This command compares XGBoost with the training median in five grouped training
folds, then fits the saved XGBoost pipeline on the training partition. The
held-out partition is checked for split integrity only.

Training and tuning use only training rows for fitting and validation. The loader checks vehicle groups across the split and returns (X, y, folds). Both commands ignore review flags. After model selection, score saved pipelines separately using PAL-18. Report the original 1,748 listings as primary and the reviewed 1,747 as a sensitivity check. If review flags are unavailable, report only the original score.

With the team file at `data/processed/palestine_cars_70_30.csv`, run `.\.venv\Scripts\python.exe -m src.training.train`. The command uses the supplied split, checks vehicle-group separation, and evaluates all three estimators on the same five grouped folds within training. It then refits each estimator on the training partition and saves the fitted estimators under `models/real_*.joblib`.

Run `.\.venv\Scripts\python.exe -m src.training.tune` to select Random Forest and SVR settings by mean validation MAE on those same folds. The command refits the selected models on all training rows and saves them under `models/tuned_*.joblib`.

## Reproduce the reported test results

From the repository root, run the scoring command with the local split CSV at `data/processed/palestine_cars_70_30.csv` and the three saved models in `models/` (`real_median_baseline.joblib`, `tuned_random_forest.joblib`, and `tuned_svr.joblib`).

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.score_holdout
```

The command reads the saved models and prints the test MAE in ILS for the original 1,748 listings and the 1,747 retained after the documented review. Supply `data/reference/listing_review_flags.csv` to reproduce the reviewed result. If the file is missing, the command prints the original score and marks the reviewed result unavailable. See the [evaluation report](reports/final-model-evaluation.md) for grouped CV results and the reason for the exclusion.

To evaluate one trusted pipeline fitted only on the team training split, place it in `models/` and run `python -m src.evaluation.score_holdout --model my_pipeline.joblib`. The pipeline must accept the four raw features and return prices in ILS. No other model files are required.

## Run the training smoke test

XGBoost now has a separate grouped tuning and frozen-model scoring workflow:
see [XGBoost commands and handoff](docs/xgboost.md#xgboost-tuning-and-separate-original-holdout-scoring)
and [its evaluation report](reports/xgboost-evaluation.md). On the original
1,748-row holdout, tuned XGBoost MAE is 12,968.66 ILS. This is separate from the
team's post-review 1,747-row report; it does not establish a project-wide winner.

After local setup, run this command from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m src.training.train --smoke-test
```

The smoke test compares the baseline, Random Forest, SVR and XGBoost on ten fictional listings. It saves the fitted pipelines under `models/smoke_test_*.joblib`, reloads them and predicts an asking price from one raw listing. The XGBoost smoke run also records its example-only metadata in `models/smoke_test_xgboost.json`.

SVR uses an RBF kernel with fixed starting settings (`C=1.0`, `epsilon=0.1`, `gamma="scale"`). The shared preprocessing standardizes model year and encodes categories. SVR also standardizes training prices using `TransformedTargetRegressor`, which automatically converts predictions back to ILS. All learned transformations are fitted within each training fold.

On the fictional sample, mean validation MAE is 14,200 ILS for the baseline, 10,035 ILS for Random Forest and approximately 8,000 ILS for SVR. These figures do not establish which model performs best on real listings.

Run the SVR behavior checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Planned workflow

- Inspect the authorized data, document units and category labels, and review missing values, inconsistent spellings and repeated listings. Check the delivered columns against `config.yaml`.
- Reserve real listings for final testing. Keep repeat listings for the same vehicle together where they can be identified. Fit learned preprocessing, including imputation, categorical encoding and any scaling, within each training fold.
- Compare the training-median baseline with Linear Regression, Decision Tree, Random Forest, Support Vector Regression (SVR) and XGBoost. Use the same validation folds and scoring function across models. Choose settings from validation results before final test evaluation.
- Streamlit loads the selected verified pipeline for the four vehicle inputs. It displays the asking price rounded to the nearest 1,000 ILS.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/raw/`, `data/reference/` | Authorized source files and private supporting material |
| `data/processed/`, `data/splits/` | Clean data and split assignments |
| `notebooks/` | Exploration and explanations |
| `src/data/`, `src/features/` | Data loading, preprocessing and feature engineering |
| `src/training/`, `src/evaluation/` | Model construction, training, tuning, persistence and shared scoring |
| `models/` | Locally stored fitted pipelines |
| `app/app.py` | Page configuration, shared state, custom sidebar navigation and dispatch |
| `app/pages/` | Home, prediction form, training results and training-data exploration |
| `app/paths.py`, `app/styles.py` | Shared repository paths and existing RTL/right-side sidebar styling |
| `app/demo_catalog.py` | Manifest training options and configuration validation |
| `reports/`, `tests/` | Shareable evaluation outputs and project checks |
| `docs/` | Team responsibilities and data/model handoff instructions |
| `config.yaml`, `requirements.txt` | Experiment settings and Python dependencies |

## Local setup

From PowerShell with Python 3.13 installed:

```powershell
git clone https://github.com/Yahya-Zyoud/Palestine-Car-Price-Prediction.git
cd Palestine-Car-Price-Prediction
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

From the repository root, launch the interface with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The UI works without a trained artifact and clearly reports unavailable predictions.
Prediction requires the cleaned v2 data, frozen split manifest and training exclusions.
Missing or invalid files disable prediction. Only training make/model pairs and
their observed fuels are supported. Suggested years are optional within 1980–2026.
Unseen combinations, years outside the pair's range and 1–4 exact matches
trigger warnings. These counts describe coverage, not prediction intervals.
Use canonical manufacturer names (e.g. Volkswagen, not VW). Model aliases
follow the make-specific preprocessing rules.

#### Training support on the prediction page

The Arabic card counts listings after catalog normalization and training exclusions.
The make/model total includes all fuels. The same-fuel subtotal spans all years.
Comparable listings match make, model and fuel within two model years on either
side, including the requested year. This five-year window provides local context
for sparse configurations. Exact matches use all four fields. The counts overlap.
The year range uses the inclusive minimum and maximum for the make/model across
fuels, so a year inside the range can still have zero exact matches.

Apply the first matching rule below.

| Support | Rule |
| --- | --- |
| Insufficient | Outside the pair's year range or zero comparable listings |
| Limited | Zero exact matches or fewer than 4 comparable listings |
| Strong | At least 5 exact matches and at least 15 comparable listings |
| Moderate | All remaining validated inputs |

The frozen training catalog contains 4,080 listings and 1,169 distinct normalized
configurations. Weighting each distinct configuration once, the median exact
count is 1 and the upper quartile is 3. The existing validation cutoff of 5
requires repeated observations above that quartile. Comparable counts have a
median of 4 and an upper quartile of 15, which set the two local count cutoffs.
No grouped SVR out-of-fold errors by coverage were available. These descriptive
rules use no holdout outcomes and imply no probability or expected error.
For future validation, rebuild counts inside each training fold before grouping
the corresponding out-of-fold errors.

Only the displayed asking price rounds to the nearest 1,000 ILS (ties round up).
Inference retains the raw estimate. Actual sale prices can differ, and mileage,
condition and accident history are unavailable.

#### Application layout

The results page displays published scores without loading private data.
Pages are imported from `app/pages/` and render only when the
entry point dispatches them. `.streamlit/config.toml` disables Streamlit's automatic
page list so the existing sidebar radio remains the sole navigation control.
`app/paths.py` resolves data, configuration and artifact paths from `__file__`,
independently of the working directory. See the
[scope and handoff guide](docs/streamlit-artifacts.md) for ownership and remaining integration.

Run the relevant tests without starting a server:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_pages.py -q
```

`pytest.ini` supplies the repository and `app/` import roots for tests; individual
test and page modules do not modify `sys.path`.

The UI uses a light green-and-white theme, Tajawal with Arabic-compatible
fallbacks, rounded cards and shared text banners. Prediction inputs sit on the
right on desktop and stack ahead of the price/summary cards on mobile. Home has
working links to all navigation targets. Place the five approved private artifacts in `models/`: `tuned_svr.joblib`, `real_training_only_linear_regression.joblib`, `tuned_decision_tree.joblib`, `tuned_random_forest.joblib`, and `tuned_xgboost.joblib`. Each prediction uses the submitted model. The experimental interval option is available only with the SVR selection. For deployment without original listings, use the aggregate-only bundle described below. Without either the bundle or the private training handoff, prediction inputs are unavailable.

## Team and access

For deployment without original listings, see the [aggregate-only deployment guide](docs/deployment.md).
The app supports an ignored `deployment_bundle/` containing verified models and
training reference/summary JSON, provisioned locally or downloaded from private storage.

Student 1 leads data engineering, Linear Regression and Decision Tree. Student 2 leads the shared ML pipeline, Random Forest, SVR and model comparison. Student 3 leads XGBoost and the main Streamlit interface and results views. Each student evaluates and saves their own models using the shared methodology.

Raw and processed listings, restricted documents and fitted models stay outside Git. Confirm source permissions before sharing data, model artifacts or listing-level results. See the [team workflow and local handoff guide](docs/team-workflow.md).

See [error analysis](reports/error_analysis/report.md), [diagnostics](reports/diagnostics/README.md) and [experimental intervals](docs/conformal.md). The optional interval uses its own fitted SVR. The default estimate remains the approved SVR.

See [extended holdout metrics](docs/extended-evaluation.md) for the [comparison table](reports/extended-evaluation.md) and [CSV](reports/extended-evaluation.csv).
