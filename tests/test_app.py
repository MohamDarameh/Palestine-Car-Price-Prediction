"""Exercise navigation, reactive inputs, and submission state without a server."""

import pytest
from streamlit.testing.v1 import AppTest

from demo_catalog import MAX_MODEL_YEAR, MIN_MODEL_YEAR
from paths import APP_DIR


pytestmark = pytest.mark.usefixtures("offline_catalog")


def prediction_page():
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
    at.radio(key="page_navigation").set_value("توقّع السعر").run()
    assert not at.exception
    return at


def fill_valid_inputs(at):
    at.selectbox(key="vehicle_make").select("Toyota").run()
    at.selectbox(key="vehicle_model").select("Corolla").run()
    at.selectbox(key="vehicle_fuel").select("Petrol")
    at.number_input(key="vehicle_year").set_value(2020)
    at.run()


def test_navigation_shows_only_selected_page():
    # Cold imports can exceed AppTest's three-second default on this machine.
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=10).run()
    pages = {
        "الرئيسية": "🚗 توقّع أسعار السيارات في فلسطين",
        "استكشاف البيانات": "استكشاف البيانات",
        "الموديلات والنتائج": "الموديلات والنتائج",
        "توقّع السعر": "🚗 قدّر سعر سيارتك",
    }
    for page, heading in pages.items():
        at.radio(key="page_navigation").set_value(page).run()
        assert not at.exception
        assert [title.value for title in at.title] == [heading]
        expected = {"توقّع السعر": 4, "استكشاف البيانات": 1}
        assert len(at.selectbox) == expected.get(page, 0)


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
    assert any("موديل متوافق" in error.value for error in at.error)
    assert at.session_state["submitted_specs"] is None


def test_validation_and_last_valid_snapshot_survive_edits_and_navigation(tmp_path, monkeypatch):
    from pages import inference
    monkeypatch.setattr(inference, "MODEL", tmp_path / "missing.joblib")
    at = prediction_page()
    at.button(key="submit_specs").click().run()
    assert len(at.error) == 4
    assert at.session_state["submitted_specs"] is None
    assert any("أدخل المواصفات واضغط" in item.value for item in at.markdown)

    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    expected = {
        "make": "Toyota", "model": "Corolla", "model_year": 2020,
        "fuel_type": "Petrol",
    }
    assert not at.exception
    assert at.session_state["submitted_specs"] == expected
    assert any("tuned_svr.joblib" in item.value for item in at.warning)
    assert not at.metric

    at.selectbox(key="vehicle_make").select("Hyundai").run()
    at.button(key="submit_specs").click().run()
    assert at.error
    assert at.session_state["submitted_specs"] == expected
    for page in ("الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "توقّع السعر"):
        at.radio(key="page_navigation").set_value(page).run()
        assert not at.exception
        assert at.session_state["submitted_specs"] == expected
    assert any("Corolla" in item.value for item in at.markdown)

    at.selectbox(key="vehicle_model").select("Elantra").run()
    assert at.selectbox(key="vehicle_fuel").value is None
    at.selectbox(key="vehicle_fuel").select("Hybrid").run()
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
    assert any("سنة صنع صحيحة" in error.value for error in at.error)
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

    if not inference.MODEL.exists() or not (inference.ROOT / "data/processed/palestine_cars_model_cleaned_v2.csv").exists():
        pytest.skip("Private tuned SVR is unavailable")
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
    assert at.warning
    assert prices == [expected]
    assert expected == pytest.approx(95002.72374144217, abs=1e-6, rel=0)
    assert at.metric[0].value == "95,000 ₪"
    assert any("دعم بيانات التدريب" in item.value for item in at.markdown)


def test_interval_toggle_and_missing_artifact(monkeypatch, tmp_path):
    from src import conformal
    from pages import inference

    if not all(p.exists() for p in (
        conformal.META, conformal.MODEL, inference.MODEL,
        inference.ROOT / "data/processed/palestine_cars_model_cleaned_v2.csv",
    )):
        pytest.skip("Private inference files unavailable")
    at = prediction_page()
    fill_valid_inputs(at)
    at.button(key="submit_specs").click().run()
    assert not at.checkbox[0].value
    assert at.metric[0].value.startswith("95,000")
    at.checkbox[0].check().run()
    assert not at.exception and len(at.metric) == 1
    assert at.metric[0].value.startswith("88,000")
    assert any("62,022" in m.value and "114,832" in m.value for m in at.markdown)
    monkeypatch.setattr(conformal, "META", tmp_path / "missing.json")
    at.run()
    assert not at.exception and not at.metric and at.warning
    at.checkbox[0].uncheck().run()
    assert not at.exception and at.metric[0].value.startswith("95,000")


def test_selector_keeps_last_submitted_model_and_loads_all_five():
    from pages import inference, prediction

    names = ["SVR", "Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]
    if any(not (inference.ROOT / "models" / (inference.ESTIMATORS[name] + ".joblib")).exists()
           for name in names):
        pytest.skip("Private model artifacts unavailable")
    at = prediction_page()
    fill_valid_inputs(at)
    assert at.selectbox(key="price_estimator").options == names
    assert at.selectbox(key="price_estimator").value == "SVR"
    previous = None
    for name in names:
        at.selectbox(key="price_estimator").select(name).run()
        if previous is not None:
            assert at.session_state["submitted_estimator"] == previous
        at.button(key="submit_specs").click().run()
        assert not at.exception and not at.error
        assert at.session_state["submitted_estimator"] == name
        assert bool(at.checkbox) == (name == "SVR")
        raw = inference.predict_price("Toyota", "Corolla", 2020, "petrol",
                                      estimator=name, on_warning=lambda _: None)
        assert at.metric[0].value == prediction.display_price(raw)
        previous = name
