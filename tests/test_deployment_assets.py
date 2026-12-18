"""Aggregate-only handoff, private download integrity, and a data-free application."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from demo_catalog import VehicleCatalog
from paths import REPO_ROOT
from src.data.export_app_assets import build_references, export_bundle
from src.deployment_assets import CATALOG, EXPLORATION, catalog_counts, load_reference, validate_exploration


@pytest.fixture
def references():
    train = pd.DataFrame([
        ["Toyota", "Corolla", 2020, "petrol", 50000, "PRIVATE_ROW", "PRIVATE_URL"],
    ] * 20 + [["Toyota", "Corolla", 2022, "hybrid", float("inf"), "PRIVATE_ROW", "PRIVATE_URL"]],
        columns=["make", "model", "model_year", "fuel_type", "asking_price_ils", "vehicle_group", "url"])
    provenance = {name: {"sha256": "a" * 64} for name in ("dataset", "split_manifest", "training_exclusions")}
    return train, *build_references(train, provenance)


def test_aggregate_handoff_preserves_support_without_listings(references):
    train, catalog, exploration = references
    original = VehicleCatalog(train)
    deployed = VehicleCatalog.from_reference(catalog)
    assert deployed.models == original.models
    assert deployed.fuels == original.fuels
    assert deployed.years == original.years
    assert deployed.counts == original.counts
    for year in (2019, 2020, 2021, 2022, 2023):
        for fuel in ("Petrol", "Hybrid"):
            assert deployed.support("Toyota", "Corolla", year, fuel) == original.support("Toyota", "Corolla", year, fuel)
            assert deployed.validate("Toyota", "Corolla", year, fuel)[1] == original.validate("Toyota", "Corolla", year, fuel)[1]
    serialized = json.dumps([catalog, exploration])
    for private in ("PRIVATE_ROW", "PRIVATE_URL", "vehicle_group", "source_row", "dataset_source"):
        assert private not in serialized
    assert all(set(row) == {"make", "model", "model_year", "fuel_type", "count"} for row in catalog["counts"])
    assert exploration["prices"] == {"valid_count": 20, "mean": 50000, "median": 50000, "min": 50000, "max": 50000}
    assert exploration["missing"]["asking_price_ils"] == 1
    assert exploration["by_year"] == [{"model_year": 2020, "count": 20, "median": 50000}]
    assert sum(row["count"] for row in exploration["histogram"]) == 20


def test_reference_cache_refreshes_and_rejects_corruption(tmp_path, references):
    _, catalog, exploration = references
    file = tmp_path / "catalog.json"
    file.write_text(json.dumps(catalog), encoding="utf-8")
    assert sum(catalog_counts(load_reference(file, "vehicle_catalog")).values()) == 21
    catalog["counts"][0]["count"] += 1
    catalog["train_rows"] += 1
    file.write_text(json.dumps(catalog), encoding="utf-8")
    assert sum(catalog_counts(load_reference(file, "vehicle_catalog")).values()) == 22
    bad = deepcopy(catalog)
    bad["counts"][0]["asking_price_ils"] = 123
    with pytest.raises(ValueError):
        catalog_counts(bad)
    exploration["histogram"][0]["count"] += 1
    with pytest.raises(ValueError):
        validate_exploration(exploration)


def test_private_downloader_is_pinned_allowlisted_and_reuses_files(tmp_path, monkeypatch, references):
    from src import deployment_download as download
    _, catalog, exploration = references
    blobs = {CATALOG: json.dumps(catalog).encode(), EXPLORATION: json.dumps(exploration).encode()}
    for name in download.MODELS:
        blobs[name] = b"test-only-model-bytes"
    monkeypatch.setattr(download, "MODELS", {name: sha256(blobs[name]).hexdigest() for name in download.MODELS})
    manifest = {"schema_version": 1, "files": {
        name: {"bytes": len(raw), "sha256": sha256(raw).hexdigest()} for name, raw in blobs.items()
    }}
    blobs["manifest.json"] = json.dumps(manifest).encode()
    settings = dict(repo_id="team/private-assets", revision="b" * 40, token="test-secret",
                    manifest_sha256=sha256(blobs["manifest.json"]).hexdigest())
    requests = []

    def fetch(url, token, limit):
        assert token == "test-secret"
        assert url.startswith("https://huggingface.co/datasets/team/private-assets/resolve/" + "b" * 40 + "/")
        name = url.split("/" + "b" * 40 + "/", 1)[1]
        requests.append(name)
        return blobs[name]

    monkeypatch.setattr(download, "_fetch", fetch)
    download.prepare_bundle(tmp_path, **settings)
    assert len(requests) == 8
    requests.clear()
    download.prepare_bundle(tmp_path, **settings)
    assert not requests
    (tmp_path / "deployment_bundle" / CATALOG).write_bytes(b"damaged")
    download.prepare_bundle(tmp_path, **settings)
    assert requests == [CATALOG]
    with pytest.raises(ValueError, match="Unapproved deployment manifest"):
        download.prepare_bundle(tmp_path, **{**settings, "manifest_sha256": "0" * 64})
    for extra in ("../outside.csv", "data/original.csv"):
        tampered = deepcopy(manifest)
        tampered["files"][extra] = {"bytes": 1, "sha256": "0" * 64}
        blobs["manifest.json"] = json.dumps(tampered).encode()
        with pytest.raises(ValueError, match="unapproved paths"):
            download.prepare_bundle(tmp_path, **{**settings, "manifest_sha256": sha256(blobs["manifest.json"]).hexdigest()})


def test_no_bearer_token_forwarded_to_cdn():
    from urllib.request import Request
    from src.deployment_download import _PrivateRedirect
    request = Request("https://huggingface.co/file", headers={"Authorization": "Bearer secret"})
    result = _PrivateRedirect().redirect_request(request, None, 302, "Found", {}, "https://cdn.example/file")
    assert not result.has_header("Authorization")
    with pytest.raises(ValueError, match="Insecure"):
        _PrivateRedirect().redirect_request(request, None, 302, "Found", {}, "http://cdn.example/file")


def test_real_bundle_matches_frozen_training_and_has_no_original_files():
    from src.data.data_loader import load_manifest_training
    from src.deployment_assets import FEATURES
    bundle = REPO_ROOT / "deployment_bundle"
    if not (bundle / CATALOG).is_file() or not (REPO_ROOT / "data/processed/palestine_cars_model_cleaned_v2.csv").is_file():
        pytest.skip("Private local handoff unavailable")
    train, provenance = load_manifest_training(REPO_ROOT, FEATURES, "asking_price_ils")
    catalog, summary = build_references(train, provenance)
    assert load_reference(bundle / CATALOG, "vehicle_catalog") == catalog
    assert load_reference(bundle / EXPLORATION, "exploration") == summary
    assert summary["train_rows"] == 4080
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    assert {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()} == {*manifest["files"], "manifest.json"}
    for name, info in manifest["files"].items():
        assert not name.endswith(".csv") and not name.startswith("data/")
        assert sha256((bundle / name).read_bytes()).hexdigest() == info["sha256"]


def test_real_app_in_isolated_copy_without_any_original_data(tmp_path):
    bundle = REPO_ROOT / "deployment_bundle"
    if not (bundle / "models/tuned_svr.joblib").is_file():
        pytest.skip("Private local deployment models unavailable")
    for directory in ("app", "src", ".streamlit", "deployment_bundle"):
        shutil.copytree(REPO_ROOT / directory, tmp_path / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "secrets.toml"))
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "models").exists()
    script = r'''
from pathlib import Path
import sys
sys.path.insert(0, str(Path('app').resolve()))
from streamlit.testing.v1 import AppTest
from pages import inference
assert not Path('data').exists() and not Path('models').exists()
from src.data import data_loader
def forbidden(*args, **kwargs):
    raise AssertionError('Original data must not be loaded')
data_loader.load_manifest_training = forbidden
data_loader.load_holdout_split = forbidden
import demo_catalog
demo_catalog.load_manifest_training = forbidden
import pandas as pd
pd.read_csv = forbidden
at = AppTest.from_file('app/app.py', default_timeout=15).run()
assert not at.exception
at.button(key='open_prediction').click().run()
assert at.radio(key='page_navigation').value == 'توقّع السعر'
at.button(key='submit_specs').click().run()
assert len(at.error) == 4 and at.session_state['submitted_specs'] is None
at.selectbox(key='vehicle_make').select('Toyota').run()
at.selectbox(key='vehicle_model').select('Corolla').run()
at.selectbox(key='vehicle_fuel').select('Petrol').run()
at.number_input(key='vehicle_year').set_value(2020).run()
prices = {}
for estimator in inference.ESTIMATORS:
    at.selectbox(key='price_estimator').select(estimator).run()
    at.button(key='submit_specs').click().run()
    assert not at.exception and not at.error
    assert len(at.metric) == 1
    prices[estimator] = inference.predict_price('Toyota', 'Corolla', 2020, 'Petrol', estimator=estimator, on_warning=lambda _: None)
assert abs(prices['SVR'] - 95002.72374144217) < 1e-6
snapshot = dict(at.session_state['submitted_specs'])
for page in ('الرئيسية', 'استكشاف البيانات', 'الموديلات والنتائج', 'توقّع السعر'):
    at.radio(key='page_navigation').set_value(page).run()
    assert not at.exception
    assert at.session_state['submitted_specs'] == snapshot
    if page == 'استكشاف البيانات':
        assert at.metric[0].value == '4,080' and len(at.dataframe) == 1
        assert len(at.get('vega_lite_chart')) == 4
assert at.selectbox(key='vehicle_make').value == 'Toyota'
assert at.selectbox(key='vehicle_model').value == 'Corolla'
assert at.selectbox(key='vehicle_fuel').value == 'Petrol'
assert at.number_input(key='vehicle_year').value == 2020
assert at.selectbox(key='price_estimator').value == 'XGBoost'
at.selectbox(key='vehicle_make').select('Hyundai').run()
assert at.selectbox(key='vehicle_model').value is None
at.button(key='submit_specs').click().run()
assert at.error and at.session_state['submitted_specs'] == snapshot
at.selectbox(key='price_estimator').select('SVR').run()
at.selectbox(key='vehicle_make').select('Toyota').run()
at.selectbox(key='vehicle_model').select('Corolla').run()
at.selectbox(key='vehicle_fuel').select('Petrol').run()
at.button(key='submit_specs').click().run()
assert not at.exception and at.metric[0].value == '95,000 ₪'
at.checkbox[0].check().run()
assert not at.exception and len(at.metric) == 1
print('All five predictions, interval, navigation, validation, dependent choices and state OK without original data')
print(prices)
'''
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CAR_ARTIFACT_")}
    environment.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK without original data" in result.stdout


def test_export_does_not_overwrite_existing_work(tmp_path):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("unchanged")
    with pytest.raises(ValueError, match="already exists"):
        export_bundle(tmp_path, tmp_path)
    assert sentinel.read_text() == "unchanged"


def test_missing_and_invalid_bundle_references_do_not_load_original_data(tmp_path, monkeypatch, references):
    from streamlit.testing.v1 import AppTest
    import paths
    import demo_catalog
    from pages import data_exploration

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(demo_catalog, "ROOT", tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("Original CSV must not be read in bundle mode")
    monkeypatch.setattr(data_exploration.pd, "read_csv", forbidden)
    (tmp_path / "deployment_bundle/references").mkdir(parents=True)
    at = AppTest.from_file(str(REPO_ROOT / "app/app.py")).run()
    at.radio(key="page_navigation").set_value("استكشاف البيانات").run()
    assert not at.exception and any("غير متاحة" in item.value for item in at.info)
    at.radio(key="page_navigation").set_value("توقّع السعر").run()
    assert not at.exception and at.warning and not at.metric
    for name in (CATALOG, EXPLORATION):
        (tmp_path / "deployment_bundle" / name).write_text("not valid JSON")
    at.run()
    assert not at.exception and at.warning and not at.metric
    at.radio(key="page_navigation").set_value("استكشاف البيانات").run()
    assert not at.exception and at.warning and not at.metric


def test_cloud_bootstrap_wiring_and_safe_failure(monkeypatch):
    import deployment
    from streamlit.testing.v1 import AppTest
    settings = {"repo_id": "team/private", "revision": "b" * 40,
                "manifest_sha256": "a" * 64, "token": "DO_NOT_DISPLAY"}
    monkeypatch.setattr(deployment.st, "secrets", {"deployment": settings})
    calls = []
    monkeypatch.setattr(deployment, "prepare_bundle", lambda root, **values: calls.append((root, values)))
    at = AppTest.from_file(str(REPO_ROOT / "app/app.py")).run()
    assert not at.exception and calls == [(REPO_ROOT, settings)]
    def unavailable(*args, **kwargs):
        raise OSError("signed-url/DO_NOT_DISPLAY")
    monkeypatch.setattr(deployment, "prepare_bundle", unavailable)
    at.run()
    assert not at.exception and len(at.error) == 1 and not at.radio
    assert "DO_NOT_DISPLAY" not in at.error[0].value
