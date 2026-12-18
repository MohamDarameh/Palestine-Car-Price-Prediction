"""PAL-24 navigation, prediction persistence, and PAL-23 results."""

import subprocess
import sys
import tomllib
import os

from streamlit.testing.v1 import AppTest

import paths
from paths import APP_DIR, REPO_ROOT


def app():
    return AppTest.from_file(str(APP_DIR / "app.py")).run()


def navigate(at, page):
    at.radio(key="page_navigation").set_value(page).run()
    assert not at.exception
    return at


def submit_valid_specs(at):
    navigate(at, "توقّع السعر")
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla").run()
    at.selectbox(key="vehicle_fuel").select("Petrol").run()
    at.number_input(key="vehicle_year").set_value(2020).run()
    at.button(key="submit_specs").click().run()
    assert not at.exception
    return dict(at.session_state["submitted_specs"])


def test_shared_paths_work_from_another_working_directory(tmp_path, monkeypatch):
    from pages import data_exploration
    monkeypatch.setattr(data_exploration, "project_path", lambda *parts: tmp_path / "missing_split.csv")
    monkeypatch.chdir(tmp_path)
    assert paths.project_path("config.yaml") == REPO_ROOT / "config.yaml"
    assert paths.project_path("data", "processed") == REPO_ROOT / "data/processed"
    assert paths.project_path("reports") == REPO_ROOT / "reports"
    assert paths.project_path("models") == REPO_ROOT / "models"
    at = app()
    navigate(at, "استكشاف البيانات")
    assert any("الإحصاءات غير متاحة" in item.value for item in at.info)
    navigate(at, "الموديلات والنتائج")
    assert len(at.table) == 1
    assert not at.info


def test_startup_in_a_fresh_python_process():
    script = """
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('app/app.py', default_timeout=10).run()
assert not at.exception, str(at.exception)
for page in at.radio(key='page_navigation').options:
    at.radio(key='page_navigation').set_value(page).run()
    assert not at.exception, str(at.exception)
print('Fresh-process startup and all four navigation targets OK')
"""
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script], cwd=REPO_ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "all four navigation targets OK" in completed.stdout


def test_startup_without_repository_on_python_path(tmp_path):
    # Cloud runs the script with app/ on sys.path, not necessarily its parent.
    script = """
import sys
from streamlit.testing.v1 import AppTest
assert sys.argv[2] not in sys.path
at = AppTest.from_file(sys.argv[1], default_timeout=15).run()
assert not at.exception, str(at.exception)
for page in at.radio(key='page_navigation').options:
    at.radio(key='page_navigation').set_value(page).run()
    assert not at.exception, str(at.exception)
print('Cloud-style imports and four pages OK')
"""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script, str(APP_DIR / "app.py"), str(REPO_ROOT)],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
        encoding="utf-8", timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Cloud-style imports and four pages OK" in completed.stdout


def test_custom_navigation_is_the_only_configured_sidebar_navigation():
    config = tomllib.loads(paths.project_path(".streamlit", "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showSidebarNavigation"] is False
    at = app()
    assert len(at.radio) == 1
    assert at.radio(key="page_navigation").options == [
        "الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "توقّع السعر",
    ]


def test_home_button_updates_navigation_and_preserves_prediction_draft(offline_catalog):
    at = app()
    at.button(key="open_prediction").click().run()
    assert not at.exception
    assert at.radio(key="page_navigation").value == "توقّع السعر"
    assert at.title[0].value == "🚗 قدّر سعر سيارتك"
    snapshot = submit_valid_specs(at)
    for page in ("الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "الرئيسية"):
        navigate(at, page)
    at.button(key="open_prediction").click().run()
    assert not at.exception
    assert at.session_state["submitted_specs"] == snapshot
    assert at.selectbox(key="vehicle_make").value == "Toyota"
    assert at.selectbox(key="vehicle_model").value == "Corolla"
    assert at.selectbox(key="vehicle_fuel").value == "Petrol"
    assert at.number_input(key="vehicle_year").value == 2020


def test_exploration_guides_setup_without_private_files(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "استكشاف البيانات")
    assert any("الإحصاءات غير متاحة" in item.value for item in at.info)
    assert not at.metric and not at.dataframe and not at.table
    assert not at.get("echarts_chart") and not at.get("tab_container")


def test_exploration_uses_training_only(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    data = tmp_path / "data" / "processed"
    data.mkdir(parents=True)
    rows = ["make,model,model_year,fuel_type,asking_price_ils,split"]
    rows += ["Toyota,Corolla,2020,petrol,50000,train"] * 20
    rows += ["Toyota,Corolla,2020,diesel,999999,test"]
    (data / "palestine_cars_70_30.csv").write_text("\n".join(rows), encoding="utf-8")

    at = navigate(app(), "استكشاف البيانات")
    assert [metric.value for metric in at.metric] == ["20", "50,000", "50,000"]
    assert len(at.get("vega_lite_chart")) == 4
    assert not at.info


def test_exploration_demo_uses_only_fictional_examples(tmp_path, monkeypatch):
    from shutil import copyfile

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    examples = tmp_path / "examples"
    examples.mkdir()
    copyfile(REPO_ROOT / "examples/smoke_test_cars.csv", examples / "smoke_test_cars.csv")
    at = navigate(app(), "استكشاف البيانات")
    at.selectbox(key="eda_dataset").set_value("بيانات تجريبية").run(timeout=12)
    assert not at.exception
    assert at.metric[0].value == "10"
    assert any("سجلات خيالية" in caption.value for caption in at.caption)
    assert len(at.get("vega_lite_chart")) == 4


def test_results_match_selected_models_without_private_files(tmp_path, monkeypatch):
    report = (REPO_ROOT / "reports/final-model-evaluation.md").read_text(encoding="utf-8")
    rows = [line.strip("|").split("|") for line in report.splitlines() if line.startswith("|")][2:8]
    expected = [[v.strip().replace("Pending", "بانتظار التقييم") for v in row[1:]] for row in rows]
    import csv

    with (REPO_ROOT / "reports/extended-evaluation.csv").open() as source:
        tree = {row["cohort"]: format(float(row["mae_ils"]), ",.2f")
                for row in csv.DictReader(source) if row["model"] == "Tuned Decision Tree"}
    expected[-1] = ["13,279.26", tree["Primary"], tree["Sensitivity"]]
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "الموديلات والنتائج")
    table = at.table[0].value
    assert list(table.columns) == ["النموذج", "التحقق المتقاطع", "الاختبار الأصلي", "بعد المراجعة"]
    assert table.iloc[:, 0].tolist() == [
        "وسيط أسعار التدريب", "Random Forest", "SVR", "XGBoost", "Linear Regression", "Decision Tree",
    ]
    assert table.iloc[:, 1:].values.tolist() == expected
    assert any("1,748" in item.value and "1,747" in item.value for item in at.caption)


def test_home_navigation_buttons_preserve_prediction_state(offline_catalog):
    at = app()
    snapshot = submit_valid_specs(at)
    for key, page in (("open_data", "استكشاف البيانات"), ("open_results", "الموديلات والنتائج")):
        navigate(at, "الرئيسية")
        at.button(key=key).click().run()
        assert not at.exception
        assert at.radio(key="page_navigation").value == page
        assert at.title[0].value == page
    navigate(at, "توقّع السعر")
    assert at.session_state["submitted_specs"] == snapshot
    assert at.selectbox(key="vehicle_model").value == "Corolla"
