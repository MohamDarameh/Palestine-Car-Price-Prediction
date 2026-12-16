import streamlit as st

from demo_catalog import (
    vehicle_catalog,
    catalog_is_demo,
    FUEL_LABELS,
    MAKE_LABELS,
    MAX_MODEL_YEAR,
    MIN_MODEL_YEAR,
)
from styles import page_header
from pages.inference import predict_price
from src.data.vehicle_reference import ReferenceUnavailable, UnsupportedVehicle, validate_vehicle, vehicle_support


def render_inputs():
    models = vehicle_catalog()
    with st.container(border=True, key="vehicle_inputs"):
        st.subheader("Vehicle specifications")
        left, right = st.columns(2)
        make = left.selectbox(
            "Manufacturer",
            options=list(models),
            index=None,
            format_func=lambda name: MAKE_LABELS.get(name, name),
            placeholder="Choose a manufacturer",
            key="vehicle_make",
            persist_state="session",
        )
        model_options = models.get(make, ())
        # Reset before rendering the model widget, using the new manufacturer's options.
        if (
            st.session_state.get("vehicle_model") is not None
            and st.session_state.vehicle_model not in model_options
        ):
            st.session_state.vehicle_model = None
        model = right.selectbox(
            "Car model",
            options=model_options,
            index=None,
            disabled=make is None,
            placeholder="Choose a model" if make else "Choose a manufacturer first",
            key="vehicle_model",
            persist_state="session",
        )
        model_year = left.number_input(
            "Model year",
            min_value=MIN_MODEL_YEAR,
            max_value=MAX_MODEL_YEAR,
            value=None,
            step=1,
            placeholder="Enter the model year",
            key="vehicle_year",
            persist_state="session",
        )
        fuel_type = right.selectbox(
            "Fuel type",
            options=list(FUEL_LABELS),
            index=None,
            format_func=FUEL_LABELS.get,
            placeholder="Choose a fuel type",
            key="vehicle_fuel",
            persist_state="session",
        )

        if catalog_is_demo():
            st.caption("Temporary demo options; estimates require the approved training reference.")
        else:
            st.caption("Options come from training data. Estimates are asking prices in ILS.")
        if make and model and fuel_type:
            try:
                coverage = vehicle_support(make, model, fuel_type)
            except (ReferenceUnavailable, UnsupportedVehicle) as exc:
                st.info(str(exc))
            else:
                st.caption(
                    f"Training vehicle groups with the same make, model and fuel, across all years: "
                    f"{coverage['vehicle_groups']} · Observed year range: "
                    f"{coverage['min_year']}–{coverage['max_year']}. "
                    "This count is not limited to the entered model year."
                )

        with st.container(horizontal_alignment="left"):
            submit_clicked = st.button(
                "Predict Price", type="primary", key="submit_specs",
                width="stretch", icon=":material/directions_car:",
            )
        if submit_clicked:
            errors = []
            if make not in models:
                errors.append("Please select a manufacturer.")
            if model not in models.get(make, ()):
                errors.append("Please select a compatible model for the manufacturer.")
            if (
                type(model_year) is not int
                or not MIN_MODEL_YEAR <= model_year <= MAX_MODEL_YEAR
            ):
                errors.append(
                    f"Please enter a valid model year between {MIN_MODEL_YEAR} and {MAX_MODEL_YEAR}."
                )
            if fuel_type not in FUEL_LABELS:
                errors.append("Please select a fuel type.")
            if not errors:
                try:
                    validate_vehicle(make, model, model_year, fuel_type)
                except (ReferenceUnavailable, UnsupportedVehicle) as exc:
                    errors.append(str(exc))
            for message in errors:
                st.error(message)
            st.session_state.prediction_errors = errors
            if not errors:
                # Independent snapshot: editing widgets never changes the last submission.
                st.session_state.submitted_specs = {
                    "make": make,
                    "model": model,
                    "model_year": model_year,
                    "fuel_type": fuel_type,
                }


def render_result():
    with st.container(border=True, key="price_card"):
        st.subheader("Estimated price", icon=":material/sell:")
        if st.session_state.prediction_errors:
            st.info("No estimate was issued for this submission. Correct the specifications and click Predict Price.")
        elif st.session_state.submitted_specs is None:
            st.subheader("Waiting for specifications")
            st.markdown("Enter the specifications and click Predict Price.")
        else:
            try:
                price = predict_price(**st.session_state.submitted_specs)
            except FileNotFoundError:
                st.warning("Estimation is unavailable: the approved model file is missing.")
            except (ReferenceUnavailable, UnsupportedVehicle) as exc:
                st.warning(str(exc))
            except (OSError, ValueError, ImportError):
                st.warning("Unable to estimate. Check the model version and vehicle specifications.")
            else:
                st.metric("Estimated asking price (ILS)", f"{price:,.0f} ₪")
                st.caption("Estimate for your last submitted specifications. The actual sale price may differ.")
        st.caption("The estimate may vary with vehicle condition and market conditions.")


def render_summary():
    with st.container(border=True, key="summary_card"):
        st.subheader("Specification summary", icon=":material/format_list_bulleted:")
        submitted = st.session_state.submitted_specs
        if submitted is None:
            st.caption("Your last valid submitted specifications will appear here.")
        else:
            st.caption("Last valid submitted specifications")
            st.markdown(f"**Manufacturer:** {MAKE_LABELS.get(submitted['make'], submitted['make'])}")
            st.markdown(f"**Car model:** {submitted['model']}")
            st.markdown(f"**Model year:** {submitted['model_year']}")
            st.markdown(f"**Fuel type:** {FUEL_LABELS[submitted['fuel_type']]}")


def render():
    page_header("🚗 Estimate Your Car Price", "Enter your vehicle specifications to estimate its asking price.")
    # The left-hand input card is first in the DOM and stacks first on mobile.
    with st.container(key="prediction_layout"):
        input_column, result_column = st.columns([1.05, 1], gap="medium")
        with input_column:
            render_inputs()
        with result_column:
            render_result()
            render_summary()
