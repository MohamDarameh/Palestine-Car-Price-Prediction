# Streamlit artifact handoff

The current checkout has no cleaned dataset, evaluation artifacts, selection
metadata, or feature-importance artifacts. The existing evaluation and model-I/O
modules are empty. The UI never trains, loads a fitted model, infers a winner
from test scores, or fabricates results.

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
    data_exploration.py
    results.py
```

`app/app.py` configures the page, initializes shared state, renders the existing
sidebar radio (`page_navigation`), and calls the selected page's `render()`.
Page imports do not render UI. `app/styles.py` applies the shared RTL and
right-side sidebar CSS on request. `app/paths.py` resolves the repository root
from its own `__file__`; pages use `paths.project_path()` to locate `config.yaml`,
`data/processed/`, `reports/`, and `models/`, regardless of their own nesting level.
Reusable CSV loading, sanitizing, fingerprinting and cached schema-aware loading
live in `src/data/data_loader.py`; chart rendering stays in
`app/pages/data_exploration.py`.

Launch from the repository root with PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The script directory supplies the `pages`, `paths`, `styles`, and `demo_catalog`
imports; the repository root supplies `src`. No runtime reload or import-path
patching is needed. `.streamlit/config.toml` sets
`client.showSidebarNavigation = false` to hide the automatic legacy page list;
the custom radio controls all four pages. `pytest.ini` provides the same import
roots for tests. The temporary catalog, prediction widget keys and independent
`submitted_specs` snapshot are preserved across sidebar navigation.

## Starting after source changes

`src/data/data_loader.py` exports the real `fingerprint`, `load_data`,
`load_cleaned_csv`, and `prepare_exploration_data` functions. The exploration
page imports the first two directly. A stale process from before that module
was updated can still report a missing export. Stop that process using Ctrl+C
in its terminal and run the documented command again from the repository root.
Browser refreshes alone do not clear server-side Python module state. Do not
add dummy exports or runtime module-reload code. Tests cover imports and all
four pages in a fresh Python subprocess without starting a server.

The first version uses native bordered containers and a light green-and-white
theme in `.streamlit/config.toml`. `app/styles.py` owns the shared text banner,
RTL, card accents, selected navigation row, and responsive sidebar/content
layout. Tajawal is requested via Google Fonts; Cairo, Segoe UI and sans-serif
remain CSS fallbacks when it is unavailable. No font package is installed.

There are no local banner images in the current checkout. Every page uses a
native text banner with a subtle green gradient; an approved car/Palestine image
can be supplied later. The reference screenshot is never used as a background.

The prediction input card is the first column in source order and appears on
the right in desktop RTL layout. Its two input columns retain the reactive
manufacturer/model relationship. The price and submitted-summary cards form the
left column. At narrow widths the input card stacks first, followed by price and
summary; the primary submit button spans the input card. All existing widget
keys and persistent draft/submission state remain unchanged.

Home has three step cards and buttons to each of the other pages, all sharing
the sidebar's `page_navigation` state. Exploration reserves three compact metric
cards (each displaying "غير متاح" without data), a preview card and a two-by-two
chart grid. Results list all five models with separate cross-validation and final
test tables in native tabs, plus performance and importance placeholders. No
price, score, ranking or chart data is fabricated.

Manual visual verification after starting the documented command:

- At desktop width, compare prediction input/right and result/summary/left
  placement, the full-width button, readable Arabic, and pale-green active nav.
- Collapse/reopen the sidebar and switch all four pages. Use all three Home
  links and confirm that the sidebar selection follows each button.
- Submit specifications, change drafts, navigate away/back and check that the
  last valid summary remains independent of the editable fields.
- At a phone width (for example 390 pixels), confirm input/price/summary order,
  stacked Home cards, readable labels, and horizontally scrollable result tables.
- Confirm that empty statistics say "غير متاح" and that no chart or price is
  displayed before real artifacts are connected.

## Cleaned listings

The exploration page currently supports a **single UTF-8 CSV** under
`data/processed/`, including subdirectories. This is a supported handoff format,
not a claim about a dataset that has already been delivered. With several CSVs,
the page asks for the approved file to be identified instead of merging them or
choosing one arbitrarily. Other formats need their actual schema and format
confirmed before a reader is implemented. Raw and synthetic directories are
never consulted by this page.

Column names are read from `config.yaml`. The current target is
`asking_price_ils`, an advertised asking price in ILS, and the predictors are
`make`, `model`, `model_year`, and `fuel_type`. The target is required. Missing
predictors are explicitly reported, counted as unavailable, and their charts
are skipped with explanatory messages. Extra columns are not sent to the UI.

All rows count toward the listing total, including rows with missing/invalid
prices. Statistics and price charts use only finite, positive numeric prices.
Years must be integers between 1886 and the current Palestinian calendar year
plus one. This sanity rule applies only to exploration and does not change the
prediction page's temporary input range. Blank categories become missing;
neither numeric nor categorical missing values are imputed. Chart pairs exclude
only rows missing their own required values. Fuel comparisons show the median
asking price, not individual sale prices. Preview data is a sanitized copy of
the first 100 rows. No source file is changed.

CSV parsing is cached using both the data file's and config file's absolute
paths, nanosecond modification times, and sizes. On the next rerun, replacing or
editing either file normally creates a new cache entry; directory discovery is
not cached. A delivery system that preserves both timestamp and size must clear
the Streamlit data cache or update the modification time after replacing a file.

## Evaluation results

There is no saved result format to implement against yet. The results page
shows explicit unavailable states for the five planned regressors, separates
cross-validation from final test reporting, and does not draw a comparison
chart or feature importances without real measurements. It rescans `reports/`
and `models/` on each rerun. Newly delivered files cause a schema-required
message rather than being silently ignored or interpreted as an invented format.

To implement the actual loader, supply an example authorized result artifact
and document:

- File format, path, schema/version, model identifiers and metric field names.
- Dataset version, split/fold identifiers, and experiment/run identifiers.
- Whether training used real-only data or augmentation, including augmentation
  settings and weights. Validation/test rows must be identified independently.
- Evaluation stage: cross-validation or final held-out test.
- MAE and RMSE in ILS, R², missing metric conventions, and whether any recorded
  negative scorer values need conversion to loss values.
- Cross-validation fold scores, or means and variability with the variability
  definition (for example standard deviation, not an unlabeled confidence bound).
- Saved selected-model metadata and its validation-based selection rationale;
  final test scores cannot be the basis for selection.
- For optional feature importance: associated model/run, method (for example
  permutation or impurity-based), feature names, importance values, and the
  evaluation data/aggregation used by the method.

Use the existing `src/evaluation/` and `src/training/model_io.py` utilities when
their real artifact contract is implemented. There is deliberately no speculative
JSON/CSV result loader and no deserialization of model artifacts in this UI.
