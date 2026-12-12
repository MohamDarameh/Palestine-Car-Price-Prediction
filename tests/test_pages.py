"""Page behavior with absent artifacts and isolated CSV fixtures, never real listings."""

import os
import subprocess
import sys
import tomllib

import pandas as pd
from streamlit.testing.v1 import AppTest


import paths
from pages import results
from paths import APP_DIR, REPO_ROOT
from src.data.data_loader import prepare_exploration_data


def app():
    return AppTest.from_file(str(APP_DIR / "app.py")).run()


def navigate(at, page):
    at.radio(key="page_navigation").set_value(page).run()
    assert not at.exception
    return at


def fixture_root(tmp_path):
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "config.yaml").write_bytes((REPO_ROOT / "config.yaml").read_bytes())
    return tmp_path / "data/processed/listings.csv"


def test_shared_paths_work_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert paths.project_path("config.yaml") == REPO_ROOT / "config.yaml"
    assert paths.project_path("data", "processed") == REPO_ROOT / "data/processed"
    assert paths.project_path("reports") == REPO_ROOT / "reports"
    assert paths.project_path("models") == REPO_ROOT / "models"
    at = navigate(app(), "استكشاف البيانات")
    assert any("لا توجد بيانات منظّفة" in item.value for item in at.info)
    navigate(at, "الموديلات والنتائج")
    assert any("لا توجد حاليًا ملفات نتائج" in item.value for item in at.info)


def test_startup_and_loading_imports_in_a_fresh_python_process():
    # A clean interpreter catches missing exports without inheriting pytest's imports.
    script = """
from src.data.data_loader import fingerprint, load_data, load_cleaned_csv, prepare_exploration_data
from streamlit.testing.v1 import AppTest
assert all(callable(helper) for helper in (fingerprint, load_data, load_cleaned_csv, prepare_exploration_data))
at = AppTest.from_file('app/app.py').run()
assert not at.exception, str(at.exception)
for page in at.radio(key='page_navigation').options:
    at.radio(key='page_navigation').set_value(page).run()
    assert not at.exception, str(at.exception)
print('Fresh-process startup and all four pages OK')
"""
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script], cwd=REPO_ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "all four pages OK" in completed.stdout


def test_custom_navigation_is_the_only_configured_sidebar_navigation():
    config = tomllib.loads(paths.project_path(".streamlit", "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showSidebarNavigation"] is False
    at = app()
    assert len(at.radio) == 1
    assert at.radio(key="page_navigation").options == [
        "الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "توقّع السعر",
    ]


def test_home_button_updates_navigation_and_preserves_prediction_draft():
    at = app()
    at.button(key="open_prediction").click().run()
    assert not at.exception
    assert at.radio(key="page_navigation").value == "توقّع السعر"
    assert at.title[0].value == "🚗 قدّر سعر سيارتك"
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla").run()
    at.selectbox(key="vehicle_fuel").select("Petrol").run()
    at.number_input(key="vehicle_year").set_value(2020).run()
    at.button(key="submit_specs").click().run()
    snapshot = dict(at.session_state["submitted_specs"])
    for page in ("الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "الرئيسية"):
        navigate(at, page)
    at.button(key="open_prediction").click().run()
    assert not at.exception
    assert at.session_state["submitted_specs"] == snapshot
    assert at.selectbox(key="vehicle_make").value == "Toyota"
    assert at.selectbox(key="vehicle_model").value == "Corolla"
    assert at.selectbox(key="vehicle_fuel").value == "Petrol"
    assert at.number_input(key="vehicle_year").value == 2020


def test_missing_data_and_results_do_not_fabricate_values(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "استكشاف البيانات")
    assert any("لا توجد بيانات منظّفة" in item.value for item in at.info)
    assert len(at.metric) == 3
    assert all(item.value == "غير متاح" for item in at.metric)
    assert not at.dataframe and not at.get("echarts_chart")
    navigate(at, "الموديلات والنتائج")
    assert len(at.dataframe) == 2
    assert list(at.dataframe[0].value["النموذج"]) == results.MODEL_NAMES
    for table in at.dataframe:
        assert (table.value.iloc[:, 1:] == "غير متاح").all().all()
    assert any("لم يُحدَّد نموذج" in item.value for item in at.info)
    assert any("لا يوجد ملف معتمد" in item.value for item in at.info)


def test_cleaned_csv_metrics_charts_and_fresh_cache(tmp_path, monkeypatch):
    source = fixture_root(tmp_path)
    source.write_text(
        "make,model,model_year,fuel_type,asking_price_ils\n"
        "Toyota,Corolla,2020,Petrol,50000\n"
        "Toyota,Yaris,2021,Hybrid,70000\n"
        "Hyundai,Elantra,2020.5,Diesel,invalid\n"
        ",,inf,,inf\n"
        "Hyundai,Tucson,1800,Diesel,-10\n", encoding="utf-8",
    )
    original = source.read_bytes()
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "استكشاف البيانات")
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["عدد الإعلانات"] == "5"
    assert metrics["خصائص التوقّع المتوفرة"] == "4 / 4"
    assert metrics["نطاق أسعار العرض (شيكل)"] == "50,000 – 70,000"
    assert len(at.get("echarts_chart")) == 4
    preview = at.dataframe[0].value
    assert preview["سعر العرض (شيكل)"].isna().sum() == 3
    assert preview["سنة الصنع"].isna().sum() == 3
    assert source.read_bytes() == original

    old_time = source.stat().st_mtime_ns
    source.write_text(source.read_text(encoding="utf-8").replace("70000", "90000"), encoding="utf-8")
    os.utime(source, ns=(old_time + 1_000_000, old_time + 1_000_000))
    at.run()
    assert not at.exception
    assert any(item.value == "50,000 – 90,000" for item in at.metric)


def test_incompatible_schema_and_multiple_files_are_explicit(tmp_path, monkeypatch):
    source = fixture_root(tmp_path)
    source.write_text("price,make\n50000,Toyota\n", encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "استكشاف البيانات")
    assert any("الأعمدة غير متوافقة" in item.value for item in at.warning)
    assert all(item.value == "غير متاح" for item in at.metric)
    assert not at.dataframe and not at.get("echarts_chart")
    source.with_name("other.csv").write_bytes(source.read_bytes())
    at.run()
    assert not at.exception
    assert any("أكثر من ملف" in item.value for item in at.warning)
    assert all(item.value == "غير متاح" for item in at.metric)


def test_partial_schema_and_no_valid_prices(tmp_path, monkeypatch):
    source = fixture_root(tmp_path)
    source.write_text("make,asking_price_ils\nToyota,invalid\n,0\n", encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "استكشاف البيانات")
    assert at.warning
    assert any(item.value == "1 / 4" for item in at.metric)
    assert any(item.value == "غير متاح" for item in at.metric)
    assert len(at.get("echarts_chart")) == 1
    assert any("لا تتوفر أسعار" in item.value for item in at.info)


def test_unknown_artifacts_are_detected_without_guessing_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "الموديلات والنتائج")
    assert not at.warning
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/evaluation.json").write_text("{}", encoding="utf-8")
    at.run()
    assert not at.exception
    assert any("قيد التحقق" in item.value for item in at.warning)
    assert len(at.get("echarts_chart")) == 0


def test_preparing_display_data_does_not_mutate_source():
    original = pd.DataFrame({
        "asking_price_ils": [100, "bad", float("inf"), -5, None],
        "model_year": [2020, 2020.5, float("inf"), 1800, None],
        "make": [" Toyota ", "", None, "Hyundai", "Toyota"],
    })
    untouched = original.copy(deep=True)
    prepared = prepare_exploration_data(original, "asking_price_ils")
    pd.testing.assert_frame_equal(original, untouched)
    assert prepared["asking_price_ils"].notna().sum() == 1
    assert prepared["model_year"].notna().sum() == 1
    assert prepared["make"].isna().sum() == 2


def test_home_exploration_and_results_buttons_preserve_prediction_state():
    at = app()
    at.button(key="open_prediction").click().run()
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla").run()
    at.selectbox(key="vehicle_fuel").select("Petrol").run()
    at.number_input(key="vehicle_year").set_value(2020).run()
    at.button(key="submit_specs").click().run()
    snapshot = dict(at.session_state["submitted_specs"])
    for key, page in (("open_data", "استكشاف البيانات"), ("open_results", "الموديلات والنتائج")):
        navigate(at, "الرئيسية")
        at.button(key=key).click().run()
        assert not at.exception
        assert at.radio(key="page_navigation").value == page
        assert at.title[0].value == page
    navigate(at, "توقّع السعر")
    assert at.session_state["submitted_specs"] == snapshot
    assert at.selectbox(key="vehicle_model").value == "Corolla"
    assert at.button(key="submit_specs").proto.label == "توقّع السعر"
