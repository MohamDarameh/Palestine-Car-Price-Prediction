# Palestine Car Price Prediction

A three-student Machine Learning project at An-Najah National University (10672311, Fall 2026). The goal is to estimate the advertised asking price of a used car in the Palestinian market from details a user can supply. The target is `asking_price_ils`, the advertised price in Israeli shekels. Training and prediction use four inputs: `make`, `model`, `model_year` (year of manufacture), and `fuel_type`. Mileage is excluded.

## Status and objectives

The Streamlit interface has four Arabic pages with custom sidebar navigation. The prediction page validates specifications and preserves the last valid submission; trained-model inference is not connected. Data exploration supports a cleaned CSV, while evaluation results remain unavailable until documented artifacts are supplied. Dataset preparation, training and evaluation utilities are still incomplete. There are no model scores or trained artifacts in this checkout.

1. Establish how accurately a training-set median predicts prices on held-out real listings. Use mean absolute error (MAE) to express the average error in shekels.
2. Compare five regressors on the same splits and evaluate whether training-data augmentation improves on the real-only results.
3. Deliver a Streamlit interface for exploring data, comparing results and estimating the asking price of one vehicle.

## Planned workflow

- Inspect the authorized data, document units and category labels, and review missing values, inconsistent spellings and repeated listings. Check the delivered columns against `config.yaml`.
- Reserve real listings for final testing. Keep repeat listings for the same vehicle together where they can be identified. Fit learned preprocessing, including imputation, categorical encoding and any scaling, within each training fold.
- Compare the training-median baseline with Linear Regression, Decision Tree, Random Forest, Support Vector Regression (SVR) and XGBoost. Use the same validation folds and scoring function across models. Choose settings from validation results before final test evaluation.
- After the real-only comparison, generate synthetic examples from training rows within each fold. Check plausibility and distributions and evaluate on the same real validation rows. The augmentation settings in `config.yaml` are candidate experiments pending review of the new data.
- The planned Streamlit app will load a saved pipeline, accept the confirmed vehicle inputs, and display an estimated asking price. Its exploration and results pages will use approved data and evaluation outputs.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/raw/`, `data/reference/` | Authorized source files and private supporting material |
| `data/processed/`, `data/splits/`, `data/synthetic/` | Clean data, split assignments and generated training examples |
| `notebooks/` | Exploration and explanations |
| `src/data/`, `src/features/` | Data loading, preprocessing and feature engineering |
| `src/augmentation/` | Training-data augmentation and validation |
| `src/training/`, `src/evaluation/` | Model construction, training, tuning, persistence and shared scoring |
| `models/` | Locally stored fitted pipelines |
| `app/app.py` | Page configuration, shared state, custom sidebar navigation and dispatch |
| `app/pages/` | Importable `render()` implementations: home, prediction, data exploration and results |
| `app/paths.py`, `app/styles.py` | Shared repository paths and existing RTL/right-side sidebar styling |
| `app/demo_catalog.py` | Clearly labelled temporary vehicle options for the prediction UI |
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

The UI works without a trained artifact and clearly reports unavailable predictions,
data and results. Pages are imported from `app/pages/` and render only when the
entry point dispatches them. `.streamlit/config.toml` disables Streamlit's automatic
page list so the existing sidebar radio remains the sole navigation control.
`app/paths.py` resolves data, configuration and artifact paths from `__file__`,
independently of the working directory. See the
[artifact handoff guide](docs/streamlit-artifacts.md) for data/result requirements.

Run the relevant tests without starting a server:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_pages.py -q
```

`pytest.ini` supplies the repository and `app/` import roots for tests; individual
test and page modules do not modify `sys.path`.

The UI uses a light green-and-white theme, Tajawal with Arabic-compatible
fallbacks, rounded cards and shared text banners. Prediction inputs sit on the
right on desktop and stack ahead of the price/summary cards on mobile. Home has
working links to all other pages. Missing data/results show unavailable statistics
and separate validation/test tables, without invented scores, prices or charts.
Vehicle inputs still use the clearly labelled temporary catalog. No local banner
image is available yet; the current gradient banner can receive one later.

After source modules have been reorganized, stop any older Streamlit process
with **Ctrl+C** in its terminal, then launch the command above again. In
particular, an older process can retain an earlier `src.data.data_loader` module
and report missing `fingerprint` or `load_data` imports even when both functions
exist on disk. A fresh process is required in that case; refreshing the browser
alone does not replace Python's imported modules. No runtime reload workarounds
are used. Session inputs survive page navigation, but restart with the server.

## Team and access

Student 1 leads data engineering, Linear Regression and Decision Tree. Student 2 leads the shared ML pipeline, Random Forest, SVR and model comparison. Student 3 leads augmentation and its validation, XGBoost, and the main Streamlit interface and results views. Each student evaluates and saves their own models using the shared methodology.

Raw, processed and synthetic listings, restricted documents and fitted models stay outside Git. Confirm source permissions before sharing data, model artifacts or listing-level results. See the [team workflow and local handoff guide](docs/team-workflow.md).
