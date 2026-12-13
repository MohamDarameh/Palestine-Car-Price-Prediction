"""Exercise navigation, reactive inputs, and submission state without a server."""

import pytest
from streamlit.testing.v1 import AppTest

from demo_catalog import MAX_MODEL_YEAR, MIN_MODEL_YEAR
from paths import APP_DIR


def prediction_page():
    at = AppTest.from_file(str(APP_DIR / "app.py")).run()
    at.radio(key="page_navigation").set_value("توقّع السعر").run()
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
        "الرئيسية": "🚗 توقّع أسعار السيارات في فلسطين",
        "استكشاف البيانات": "استكشاف البيانات",
        "الموديلات والنتائج": "الموديلات والنتائج",
        "توقّع السعر": "🚗 قدّر سعر سيارتك",
    }
    for page, heading in pages.items():
        at.radio(key="page_navigation").set_value(page).run()
        assert not at.exception
        assert [title.value for title in at.title] == [heading]
        assert len(at.selectbox) == (3 if page == "توقّع السعر" else 0)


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
    assert at.selectbox(key="vehicle_model").options == ["Elantra", "Tucson"]
    at.button(key="submit_specs").click().run()
    assert any("موديل متوافق" in error.value for error in at.error)
    assert at.session_state["submitted_specs"] is None


def test_validation_and_last_valid_snapshot_survive_edits_and_navigation():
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
    assert any("لم يتم ربط النموذج" in item.value for item in at.markdown)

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
