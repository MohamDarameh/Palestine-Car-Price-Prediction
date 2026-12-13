# Streamlit scope and handoff

## Ownership in Linear

- [PAL-24](https://linear.app/palestine-car-ml/issue/PAL-24/build-the-home-results-and-prediction-views): Mohammad owns the main interface, Home, vehicle inputs and per-car prediction result/specification summary.
- [PAL-22](https://linear.app/palestine-car-ml/issue/PAL-22/build-the-data-exploration-page): Deaa owns the cleaned-data exploration page.
- [PAL-23](https://linear.app/palestine-car-ml/issue/PAL-23/build-the-training-and-models-page): Yahya owns training settings, model comparisons and evaluation results.

The prediction page retains submitted specifications. PAL-22 reads the approved split CSV at `data/processed/palestine_cars_70_30.csv`. The data page shows training-set summaries without displaying individual listings.
PAL-23 displays aggregate scores from the [interim report](../reports/final-model-evaluation.md).
Update the table in `app/pages/results.py` when scores change. The page tests
compare every displayed score with the report, including pending entries.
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

## Remaining PAL-24 integration

The temporary catalog in `app/demo_catalog.py` is labelled as demonstration
options. Its categories are not a trained-model contract. The prediction form
prepares `make`, `model`, `model_year`, and `fuel_type` in an independent
`submitted_specs` dictionary. Do not display an invented estimate.

Once PAL-12's trusted fitted pipeline and input contract are delivered, build
its raw one-row DataFrame, call the agreed pipeline's `predict()`, and display
ILS without hand-encoding categories. The pipeline handles preprocessing.
PAL-25 covers verifying the same inputs/artifact against the prediction script.
