# Streamlit scope and handoff

## Ownership in Linear

- [PAL-24](https://linear.app/palestine-car-ml/issue/PAL-24/build-the-home-results-and-prediction-views): Mohammad owns the main interface, Home, vehicle inputs and per-car prediction result/specification summary.
- [PAL-22](https://linear.app/palestine-car-ml/issue/PAL-22/build-the-data-exploration-page): Deaa owns the cleaned-data exploration page.
- [PAL-23](https://linear.app/palestine-car-ml/issue/PAL-23/build-the-training-and-models-page): Yahya owns training settings, model comparisons and evaluation results.

The prediction page retains submitted specifications. PAL-22 reads the approved split CSV at `data/processed/palestine_cars_70_30.csv`. The data page shows training-set summaries without displaying individual listings.
PAL-23 displays aggregate scores from the [comparison report](../reports/final-model-evaluation.md).
Update the table in `app/pages/results.py` when scores change. The page tests
compare every displayed score with the report.
The interface requires no private listings or fitted pipelines to start.

## Application organization

```text
app/
  app.py
  paths.py
  styles.py
  demo_catalog.py
  pages/
    __init__.py
    home.py
    inference.py         # shared SVR prediction and CLI
    prediction.py
    data_exploration.py  # PAL-22 training-data exploration
    results.py           # PAL-23 grouped CV and holdout results
```

The entry point owns page configuration, shared state, the `page_navigation`
sidebar radio and page dispatch. Shared paths resolve from `app/paths.py` rather
than the working directory. Shared styling retains the Arabic RTL, light/green
theme, right-side collapsible sidebar and responsive layout. Automatic Streamlit
page navigation remains disabled in `.streamlit/config.toml`.

Launch from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Tests run without a server:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_pages.py -q
```

## PAL-24 and PAL-25 model handoff

Use the private team artifact `models/tuned_svr.joblib` with SHA-256
`a1688ecdc8a6bb6fb58afb2d460fda4df37e691247d65a35295d623ad7319c0a`.
Keep the model and CSV out of Git. Obtain the exact artifact through the approved team channel.
Rebuilding a model can change its bytes. Verify any replacement and repeat the parity check
before updating the digest and expected result together.

SVR achieved the lowest mean grouped validation MAE (10,286.46 ILS).
The app and CLI pass make, model, model year and lowercase fuel type to the saved pipeline.
The pipeline normalizes model aliases and transforms the inputs. Make and model choices come
from training rows when available. Without that CSV only six example pairs are offered.
A missing or mismatched model produces a warning and no price.

Run from the repository root with the project environment active.

```powershell
python -m app.pages.inference Toyota Corolla 2020 petrol
python -m pytest tests/test_app.py -k svr_app_matches_script -q
```

For a 2020 Toyota Corolla with petrol fuel, the reference output before rounding is
`95002.72374144217` ILS. The Arabic UI displays `95,003 ₪`. The test compares the UI call
with the CLI before rounding and checks the displayed price. It skips when the private
artifact is absent.

### Data exploration

Select the team split CSV or the ten fictional examples on the data page. The team option shows training summaries only. The sample lets the page run before the team CSV is installed. The SVR importance chart uses the published PAL-21 results for the team data.
