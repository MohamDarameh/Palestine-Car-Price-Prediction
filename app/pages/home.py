"""Project introduction and entry point to the existing prediction page."""

import streamlit as st

from styles import page_header


def open_page(page):
    st.session_state.page_navigation = page


def open_prediction():
    # Callbacks run before the sidebar radio is rendered on the next rerun.
    open_page("Predict Price")


def render():
    page_header(
        "🚗 Car Price Prediction in Palestine",
        "Estimate advertised asking prices for used cars in the Palestinian market "
        "using machine learning.",
    )
    with st.container(horizontal_alignment="left"):
        st.button(
            "Estimate Your Car Price", type="primary", key="open_prediction",
            on_click=open_prediction, icon=":material/directions_car:",
        )
    st.caption("Estimates reflect advertised asking prices and may differ from actual sale prices.")
    st.subheader("Three simple steps")
    steps = (
        ("1 · Choose specifications", "Select the manufacturer, model, model year and fuel type.", ":material/tune:"),
        ("2 · Request an estimate", "Click Predict Price to validate and submit the specifications.", ":material/touch_app:"),
        ("3 · View the result", "View the estimated asking price in ILS and your specification summary.", ":material/sell:"),
    )
    with st.container(key="home_steps"):
        columns = st.columns(3)
        for index, (title, description, icon) in enumerate(steps):
            with columns[index].container(border=True, height="stretch", key=f"card_step_{index}"):
                st.subheader(title, icon=icon)
                st.markdown(description)
    st.subheader("Explore the application")
    with st.container(key="home_links"):
        columns = st.columns(2)
        for column, title, description, label, key, icon in (
            (columns[0], "Data Exploration", "Explore asking prices, fuel types and prices by model year.", "Explore Data", "open_data", ":material/bar_chart:"),
            (columns[1], "Models & Results", "Compare model errors and review training settings.", "View Models & Results", "open_results", ":material/layers:"),
        ):
            with column.container(border=True, height="stretch", key=f"card_{key}"):
                st.subheader(title, icon=icon)
                st.markdown(description)
                st.button(label, key=key, on_click=open_page, args=(title,), width="stretch")
