# Streamlit scope and handoff

## Ownership in Linear

- [PAL-24](https://linear.app/palestine-car-ml/issue/PAL-24/build-the-home-results-and-prediction-views): Mohammad owns the main interface, Home, vehicle inputs and per-car prediction result/specification summary.
- [PAL-22](https://linear.app/palestine-car-ml/issue/PAL-22/build-the-data-exploration-page): Deaa owns the cleaned-data exploration page.
- [PAL-23](https://linear.app/palestine-car-ml/issue/PAL-23/build-the-training-and-models-page): Yahya owns training settings, model comparisons and evaluation results.

This branch keeps PAL-24's Home, prediction interface, validation, persistent
inputs and submitted summary. `app/pages/data_exploration.py` and
`app/pages/results.py` are only navigation handoffs for teammate-owned pages;
they do not load datasets/results, compute statistics, create charts, compare
models or show feature importance. PAL-24's per-car results remain in
`app/pages/prediction.py` as `render_result()` and `render_summary()`.

The data reader/cleaner previously added with the exploration page has been
removed. `src/data/data_loader.py` is restored to its original empty placeholder.
No existing datasets, artifacts or teammate implementation were changed.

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
    data_exploration.py  # PAL-22 handoff only
    results.py           # PAL-23 handoff only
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

Teammates can replace the two navigation handoffs with their PAL-22 and PAL-23
page renderers while retaining the existing sidebar labels. This cleanup does
not implement those tasks or change their Linear statuses.
