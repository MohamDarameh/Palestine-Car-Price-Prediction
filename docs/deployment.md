# Deployment without original listings

The app runs with trained artifacts and an aggregate handoff. Original CSV files,
split manifests, review files, listing IDs, URLs and individual asking prices are
not included. No training or evaluation runs during deployment. Local development
without a bundle retains the existing private-data workflow.

## Build locally

From the repository root, with the approved private training handoff and models:

```powershell
.\.venv\Scripts\python.exe -m src.data.export_app_assets
```

The existing loader reads the authoritative frozen manifest, selects training rows
only, and creates the ignored directory:

```text
deployment_bundle/
    manifest.json
    references/
        vehicle_catalog.json
        exploration.json
    models/
        tuned_svr.joblib
        real_training_only_linear_regression.joblib
        tuned_decision_tree.joblib
        tuned_random_forest.joblib
        tuned_xgboost.joblib
        conformal_v1.joblib     # optional verified pair
        conformal_v1.json
```

The exporter refuses to overwrite an existing directory. Build later revisions
with `--output <new-path>` and retain the prior bundle until review is complete.
`--references-only` exports the two references when models are provisioned separately.
The cloud bootstrap requires all five normal models. Model fingerprints must match
the existing approved pins. No directories are copied wholesale from `data/` or `models/`.

The catalog stores one make/model/year/fuel configuration and its listing count,
without prices or vehicle-group IDs. This preserves validation, nearby-year counts
and support labels exactly. Counts refer to listings, not unique vehicles. Some
configurations have count one. This is a derived reference, not a guarantee of
anonymization; keep it private with the models.

Exploration contains training totals, price mean/median/range, missing-value counts,
12 histogram bins, manufacturer/fuel counts and yearly medians for years with at
least 20 valid prices. The table shows manufacturer totals rather than individual
listings. Statistics use the same authoritative training partition as the catalog,
instead of the older CSV's embedded split labels. Source hashes record provenance
without listing keys. JSON parsing is cached by content; replacing a file is visible
without a cache reset. An incomplete bundle does not fall back to original data.

The entrypoint resolves the repository root via `app/paths.py` and adds it once
to the Python import path before loading pages. This also supports cloud workers
whose working directory is outside the repository. Page modules do not patch
the import path or reload modules.

## Private storage and cloud settings

1. Create a **private Dataset repository** on Hugging Face.
2. Upload only the **contents** of `deployment_bundle/` to its root, preserving
   `references/` and `models/`. Do not upload the project or `data/`.
3. Record the resulting **40-character commit SHA** from Hugging Face; do not use `main`.
4. Create a fine-grained token with **read access only to that repository**.
5. Record the manifest SHA-256 printed by the exporter.

For Streamlit Community Cloud, use repository
`Yahya-Zyoud/Palestine-Car-Price-Prediction`, the reviewed deployment branch,
entrypoint `app/app.py`, Python 3.13 and the existing pinned `requirements.txt`.
In Advanced settings → Secrets, replace all placeholders below:

```toml
[deployment]
repo_id = "YOUR_ACCOUNT/palestine-car-artifacts"
revision = "YOUR_40_CHARACTER_HUGGING_FACE_COMMIT_SHA"
manifest_sha256 = "THE_64_CHARACTER_SHA256_PRINTED_BY_THE_EXPORTER"
token = "YOUR_READ_ONLY_HUGGING_FACE_TOKEN"
```

The bootstrap downloads only allowlisted files, checks the pinned manifest, each
file's size and SHA-256, and the five approved model hashes. Cross-host HTTPS
redirects do not receive the bearer token. Files replace atomically. Matching local
files need no network access; after loss of ephemeral storage they download again.
Public error messages never include tokens or signed URLs. With no deployment
settings, the app makes no download requests.

Equivalent environment variables (overriding secrets) are `CAR_ARTIFACT_REPO_ID`,
`CAR_ARTIFACT_REVISION`, `CAR_ARTIFACT_MANIFEST_SHA256` and `CAR_ARTIFACT_TOKEN`.
Alternatively provision `deployment_bundle/` directly and omit these settings.
GitHub holds code, tests and documentation only. The bundle and
`.streamlit/secrets.toml` remain ignored.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_pages.py tests/test_vehicle_validation.py tests/test_deployment_assets.py -q
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Tests copy code and the bundle into an isolated directory with no `data/` or original
`models/`. They verify four pages, the Home shortcut, dependent choices, validation,
five model predictions, the optional interval and draft/submission state across
navigation. Local references are compared against the frozen training partition
when available. Private downloads use mocked HTTP in tests, without uploads or a
live private-storage connection.

The default query Toyota / Corolla / 2020 / Petrol still yields
95,002.72374144217 ILS internally, displayed as 95,000 ILS with the existing rounding.
Published results and preprocessing stay unchanged. Check sidebar collapse/reopen
and mobile layout in a browser after deployment; AppTest cannot establish visual
correctness. Actual cloud connectivity still needs the private repository and secrets.
