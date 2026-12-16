"""Exercise navigation, reactive inputs, and submission state without a server."""

import pytest
from streamlit.testing.v1 import AppTest

from demo_catalog import MAX_MODEL_YEAR, MIN_MODEL_YEAR
from paths import APP_DIR


pytestmark = pytest.mark.usefixtures("app_training_reference")


def prediction_page():
    at = AppTest.from_file(str(APP_DIR / "app.py")).run()
    at.radio(key="page_navigation").set_value("Predict Price").run()
    assert not at.exception
    return at


def fill_valid_inputs(at):
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla")
    at.selectbox(key="vehicle_fuel").select("Petrol")
    at.number_input(key="vehicle_year").set_value(2020)
    at.run()


def test_navigation_shows_only_selected_page():
    at = AppTest.from_file(str(APP_DIR / "app.py")).run()
    pages = {
        "Home": "🚗 Car Price Prediction in Palestine",
        "Data Exploration": "Data Exploration",
        "Models & Results": "Models & Results",
        "Predict Price": "🚗 Estimate Your Car Price",
    }
    for page, heading in pages.items():
        at.radio(key="page_navigation").set_value(page).run()
        assert not at.exception
        assert [title.value for title in at.title] == [heading]
        assert len(at.selectbox) == (3 if page == "Predict Price" else 0)


def test_explicit_choices_and_dependent_model_reset():
    at = prediction_page()
    for key in ("vehicle_make", "vehicle_model", "vehicle_fuel"):
        assert at.selectbox(key=key).value is None
    assert at.selectbox(key="vehicle_model").disabled
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla").run()
    at.selectbox(key="vehicle_make").select("Hyundai").run()
    assert not at.exception
    assert at.selectbox(key="vehicle_model").value is None
    assert {"Elantra", "Tucson"} <= set(at.selectbox(key="vehicle_model").options)
    at.button(key="submit_specs").click().run()
    assert any("compatible model" in error.value for error in at.error)
    assert at.session_state["submitted_specs"] is None


def test_validation_and_last_valid_snapshot_survive_edits_and_navigation(tmp_path, monkeypatch):
    from pages import inference
    monkeypatch.setattr(inference, "MODEL", tmp_path / "missing.joblib")
    at = prediction_page()
    at.button(key="submit_specs").click().run()
    assert len(at.error) == 4
    assert at.session_state["submitted_specs"] is None
    assert any("No estimate was issued" in item.value for item in at.info)

    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    expected = {
        "make": "Toyota", "model": "Corolla", "model_year": 2020,
        "fuel_type": "Petrol",
    }
    assert not at.exception
    assert at.session_state["submitted_specs"] == expected
    assert any("approved model file is missing" in item.value for item in at.warning)
    assert not at.metric

    at.selectbox(key="vehicle_make").select("Hyundai").run()
    at.button(key="submit_specs").click().run()
    assert at.error
    assert at.session_state["submitted_specs"] == expected
    for page in ("Home", "Data Exploration", "Models & Results", "Predict Price"):
        at.radio(key="page_navigation").set_value(page).run()
        assert not at.exception
        assert at.session_state["submitted_specs"] == expected
    assert any("Corolla" in item.value for item in at.markdown)

    at.selectbox(key="vehicle_model").select("Elantra").run()
    at.selectbox(key="vehicle_fuel").select("Hybrid").run()
    at.number_input(key="vehicle_year").set_value(2023).run()
    at.button(key="submit_specs").click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["submitted_specs"]["model"] == "Elantra"
    assert at.session_state["submitted_specs"]["make"] == "Hyundai"


@pytest.mark.parametrize("year", [MIN_MODEL_YEAR - 1, MAX_MODEL_YEAR + 1])
def test_out_of_range_year_is_not_submitted(year):
    at = prediction_page()
    fill_valid_inputs(at)
    at.number_input(key="vehicle_year").set_value(year)
    at.button(key="submit_specs").click().run()
    assert not at.exception
    assert any("valid model year" in error.value for error in at.error)
    assert at.session_state["submitted_specs"] is None

def test_untrusted_model_is_rejected(tmp_path, monkeypatch):
    from pages import inference

    model = tmp_path / "wrong.joblib"
    model.write_bytes(b"incorrect version")
    monkeypatch.setattr(inference, "MODEL", model)
    with pytest.raises(ValueError, match="approved version"):
        inference.predict_price("Toyota", "Corolla", 2020, "Petrol")


def test_svr_app_matches_script_before_rounding(monkeypatch):
    import subprocess
    import sys
    from pages import inference

    from src.data.vehicle_reference import REFERENCE_PATH
    if not inference.MODEL.exists() or not REFERENCE_PATH.exists():
        pytest.skip("Private tuned SVR or official training reference is unavailable")
    from pages import prediction

    prices = []

    def capture(**kwargs):
        value = inference.predict_price(**kwargs)
        prices.append(value)
        return value

    monkeypatch.setattr(prediction, "predict_price", capture)
    at = prediction_page()
    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    assert not at.exception
    expected = float(subprocess.check_output(
        [sys.executable, "-m", "app.pages.inference", "Toyota", "Corolla", "2020", "petrol"],
        cwd=inference.ROOT, text=True,
    ))
    assert prices == [expected]
    assert expected == pytest.approx(95002.72374144217, abs=1e-6, rel=0)
    assert at.metric[0].value == f"{expected:,.0f} ₪"


def test_unsupported_submission_hides_price_but_preserves_last_valid_summary():
    at = prediction_page()
    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    snapshot = dict(at.session_state["submitted_specs"])
    at.number_input(key="vehicle_year").set_value(2021).run()
    at.button(key="submit_specs").click().run()
    assert not at.exception
    assert any("outside the training range" in item.value for item in at.error)
    assert not at.metric
    assert at.session_state["submitted_specs"] == snapshot
    at.radio(key="page_navigation").set_value("Home").run()
    at.button(key="open_prediction").click().run()
    assert at.number_input(key="vehicle_year").value == 2021
    assert at.session_state["submitted_specs"] == snapshot
    assert not at.metric


def test_unsupported_fuel_does_not_submit_or_show_price():
    at = prediction_page()
    fill_valid_inputs(at)
    at.selectbox(key="vehicle_fuel").select("Electric").run()
    at.button(key="submit_specs").click().run()
    assert not at.exception
    assert any("selected fuel type" in item.value for item in at.error)
    assert at.session_state["submitted_specs"] is None
    assert not at.metric


def test_demo_fallback_is_labelled_and_cannot_predict(tmp_path, monkeypatch):
    from src.data import vehicle_reference
    monkeypatch.setattr(vehicle_reference, "REFERENCE_PATH", tmp_path / "missing.csv")
    at = prediction_page()
    assert any("Temporary demo options" in item.value for item in at.caption)
    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    assert not at.exception
    assert any("Vehicle reference data" in item.value for item in at.error)
    assert not at.metric
