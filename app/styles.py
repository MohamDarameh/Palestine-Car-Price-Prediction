"""Shared Arabic RTL and right-side sidebar styles."""

import streamlit as st


def apply_styles():
    st.html("""
<style>
    main h1, main h2, main h3, main p,
    main label, main input, main [role="combobox"] {
        direction: rtl;
        text-align: right;
    }

    .st-key-vehicle_inputs {
        direction: rtl;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stToolbar"] > div {
        flex-direction: row-reverse;
    }

    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] p,
    .st-key-page_navigation {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stSidebar"][data-collapsed="true"] {
        transform: translateX(100%);
        visibility: hidden;
    }
</style>
""")
