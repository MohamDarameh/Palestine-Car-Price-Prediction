"""PAL-24 navigation, prediction persistence, and PAL-23 results."""

import subprocess
import re
import sys
import tomllib

import pytest

from streamlit.testing.v1 import AppTest

import paths
from paths import APP_DIR, REPO_ROOT


pytestmark = pytest.mark.usefixtures("app_training_reference")


def app():
    return AppTest.from_file(str(APP_DIR / "app.py")).run()


def navigate(at, page):
    at.radio(key="page_navigation").set_value(page).run()
    assert not at.exception
    return at


def submit_valid_specs(at):
    navigate(at, "Predict Price")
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
    navigate(at, "Data Exploration")
    assert any("approved local split file" in item.value for item in at.info)
    navigate(at, "Models & Results")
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


def test_custom_navigation_is_the_only_configured_sidebar_navigation():
    config = tomllib.loads(paths.project_path(".streamlit", "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showSidebarNavigation"] is False
    at = app()
    assert len(at.radio) == 1
    assert at.radio(key="page_navigation").options == [
        "Home", "Data Exploration", "Models & Results", "Predict Price",
    ]


def test_home_button_updates_navigation_and_preserves_prediction_draft():
    at = app()
    at.button(key="open_prediction").click().run()
    assert not at.exception
    assert at.radio(key="page_navigation").value == "Predict Price"
    assert at.title[0].value == "🚗 Estimate Your Car Price"
    snapshot = submit_valid_specs(at)
    for page in ("Home", "Data Exploration", "Models & Results", "Home"):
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
    at = navigate(app(), "Data Exploration")
    assert any("approved local split file" in item.value for item in at.info)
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

    at = navigate(app(), "Data Exploration")
    assert [metric.value for metric in at.metric] == ["20", "50,000", "50,000"]
    assert len(at.get("vega_lite_chart")) == 3
    assert not at.info


def test_results_match_interim_report_without_private_files(tmp_path, monkeypatch):
    report = (REPO_ROOT / "reports/final-model-evaluation.md").read_text(encoding="utf-8")
    rows = [line.strip("|").split("|") for line in report.splitlines() if line.startswith("|")][2:8]
    expected = [[v.strip() for v in row[1:]] for row in rows]
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    at = navigate(app(), "Models & Results")
    table = at.table[0].value
    assert list(table.columns) == ["Model", "Cross-validation", "Original holdout", "Reviewed holdout"]
    assert table.iloc[:, 0].tolist() == [
        "Training-median baseline", "Random Forest", "SVR", "XGBoost", "Linear Regression", "Decision Tree",
    ]
    assert table.iloc[:, 1:].values.tolist() == expected
    assert any("1,748" in item.value and "1,747" in item.value for item in at.caption)


def test_home_navigation_buttons_preserve_prediction_state():
    at = app()
    snapshot = submit_valid_specs(at)
    for key, page in (("open_data", "Data Exploration"), ("open_results", "Models & Results")):
        navigate(at, "Home")
        at.button(key=key).click().run()
        assert not at.exception
        assert at.radio(key="page_navigation").value == page
        assert at.title[0].value == page
    navigate(at, "Predict Price")
    assert at.session_state["submitted_specs"] == snapshot
    assert at.selectbox(key="vehicle_model").value == "Corolla"


def test_all_pages_and_validation_messages_are_english():
    at = app()
    for page in ("Home", "Data Exploration", "Models & Results", "Predict Price"):
        navigate(at, page)
        if page == "Predict Price":
            at.button(key="submit_specs").click().run()
        assert not at.exception
        for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "table"):
            for element in getattr(at, kind):
                assert not re.search(r"[\u0600-\u06ff]", str(element.value))
        for kind in ("selectbox", "number_input", "radio", "button"):
            for widget in getattr(at, kind):
                assert not re.search(r"[\u0600-\u06ff]", widget.label)


def test_previous_language_navigation_value_does_not_break_startup():
    at = AppTest.from_file(str(APP_DIR / "app.py"))
    at.session_state["page_navigation"] = "previous-language-page"
    at.run()
    assert not at.exception
    assert at.radio(key="page_navigation").value == "Home"
