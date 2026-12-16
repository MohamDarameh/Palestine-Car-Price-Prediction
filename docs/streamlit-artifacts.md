# Streamlit scope and handoff

## Ownership in Linear

- [PAL-24](https://linear.app/palestine-car-ml/issue/PAL-24/build-the-home-results-and-prediction-views): Mohammad owns the main interface, Home, vehicle inputs and per-car prediction result/specification summary.
- [PAL-22](https://linear.app/palestine-car-ml/issue/PAL-22/build-the-data-exploration-page): Deaa owns the cleaned-data exploration page.
- [PAL-23](https://linear.app/palestine-car-ml/issue/PAL-23/build-the-training-and-models-page): Yahya owns training settings, model comparisons and evaluation results.

The prediction page retains submitted specifications. PAL-22 reads the approved split CSV at `data/processed/palestine_cars_70_30.csv`. The data page shows training-set summaries without displaying individual listings.
PAL-23 displays aggregate scores from the [comparison report](../reports/final-model-evaluation.md).
Update the table in `app/pages/results.py` when scores change. The page tests
compare every displayed score with the report.
The interface requires no private listings or fitted pipelines to start. Price
estimation requires both the verified pipeline and the official training reference.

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
than the working directory. Shared styling uses English LTR text and the light/green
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
from training rows when available. Without that CSV only six explicitly labelled
demo pairs are offered and no price is issued. A missing or mismatched model
produces a warning and no price.

Run from the repository root with the project environment active.

```powershell
python -m app.pages.inference Toyota Corolla 2020 petrol
python -m pytest tests/test_app.py -k svr_app_matches_script -q
```

For a 2020 Toyota Corolla with petrol fuel, the reference output before rounding is
`95002.72374144217` ILS. The English UI displays `95,003 ₪`. The test compares the UI call
with the CLI before rounding and checks the displayed price. It skips when the private
artifact is absent.

## PAL-24 supported estimates and session state

`src/data/vehicle_reference.py` reads only predictor/group/split columns from
the official CSV. It normalizes existing model aliases and lowercase fuel labels,
then uses training rows exclusively. Test rows and their prices never establish
coverage. Missing/malformed references and overlapping train/test groups prevent
an estimate.

The model selector lists models observed under the selected manufacturer and
resets an incompatible choice when the manufacturer changes. Both the form and
CLI reject unsupported make/model/fuel combinations and years outside that
combination's observed range. This version withholds all out-of-range estimates.
Being inside the range does not mean the exact year has examples or guarantee
accuracy. No model is fitted and the approved SVR digest is unchanged.

The support caption counts distinct recorded `vehicle_group` values with the
same make, model and fuel across all years, beside their observed year range.
It is not a count matching the entered year or a confidence measure.

Invalid submissions hide the price for that attempt and retain the last valid
submitted specification summary. Editing an unsent draft leaves the last
submitted estimate and summary intact. All four inputs, summary and invalid
submission state survive sidebar navigation and Home shortcuts within a browser
session; they are not permanent storage across server restarts/new sessions.

Model/reference loading is cached by file path, modification timestamp and size.
On an observed model-file change the approved SHA-256 is verified again before
loading. Reference callers receive copies. Private artifacts remain ignored.

Manual checks after starting the existing app:

1. Use all Home shortcuts and confirm the sidebar selection follows.
2. Toyota / Corolla / 2020 / petrol: 95,002.72374144217 ILS before rounding,
   displayed as 95,003 ILS. Compare with the CLI command above.
3. Skoda / Octavia / 2015 / diesel: the approved SVR returns about 52,835.42
   ILS before rounding. This is a different model from XGBoost.
4. Changing manufacturer clears an incompatible model. The CLI also rejects
   wrong make/model and unknown-model requests.
5. Toyota / Corolla / 2021 / petrol is outside observed coverage: no price,
   a range explanation, and the previous valid summary retained.
6. Switch across all pages, return using the Home prediction button, and verify
   the draft and summary. A valid resubmission restores a price.
7. Collapse/reopen the right sidebar and check the form on a narrow screen.

Automated checks:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_pages.py tests/test_vehicle_reference.py -q
```

Known visual limitation: form text can disappear after collapsing/reopening the
right sidebar. This remains unresolved; passing state tests does not establish
that the browser rendering issue is fixed.

Reference tests use isolated fixtures. Model/CLI parity also uses the trusted
local SVR when available. PAL-22/PAL-23 data/evaluation behavior, evaluation reports,
datasets and trained models remain unchanged. PAL-22/PAL-23 visible labels were
translated to English; their data/evaluation logic and scores were preserved. Experimental conformal artifacts
are not activated or presented as uncertainty bounds in this form.
