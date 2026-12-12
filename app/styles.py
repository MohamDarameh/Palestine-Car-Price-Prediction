"""Shared Arabic RTL and right-side sidebar styles."""

import streamlit as st


def apply_styles():
    st.html("""
<style>
    main, [data-testid="stSidebar"] {
        font-family: 'Tajawal', 'Cairo', 'Segoe UI', sans-serif;
    }

    main h1, main h2, main h3, main p,
    main label, main input, main table, main [role="combobox"] {
        direction: rtl;
        text-align: right;
    }

    .st-key-vehicle_inputs, .st-key-prediction_layout,
    .st-key-home_steps, .st-key-home_links, .st-key-data_stats,
    .st-key-chart_grid, .st-key-results_charts {
        direction: rtl;
    }

    .st-key-page_banner {
        background: radial-gradient(ellipse at 10% 15%, #dcefe3, transparent 60%),
                    linear-gradient(120deg, #f0f8f3, #ffffff 80%);
        border: 1px solid #e0eae4;
        border-radius: 20px;
        padding: 1.8rem 2rem;
        margin-bottom: .5rem;
        min-height: 175px;
    }

    .st-key-page_banner h1 {
        font-size: clamp(1.55rem, 2.5vw, 2.5rem);
        line-height: 1.5;
        padding-top: 0;
    }

    .st-key-page_banner p { color: #4b6254; }

    .st-key-vehicle_inputs, .st-key-summary_card,
    [class*="st-key-card_"] {
        background: #ffffff;
        box-shadow: 0 3px 14px rgb(29 64 43 / 4%);
    }

    .st-key-price_card {
        background: linear-gradient(130deg, #effaf2, #ffffff);
    }

    .st-key-price_card h3 { color: #166534; }

    .st-key-data_stats [data-testid="stMetric"] { direction: rtl; text-align: right; }
    .st-key-data_stats [data-testid="stMetricValue"] { color: #166534; }

    .st-key-page_navigation [role="radiogroup"] > div { width: 100%; }

    .st-key-page_navigation label {
        width: 100%;
        padding: .8rem 1rem;
        border-radius: 12px;
        margin-bottom: .3rem;
        transition: background-color .15s;
    }

    .st-key-page_navigation label:hover { background: #f1f7f3; }

    .st-key-page_navigation label[data-selected="true"] {
        background: #daf3df;
        color: #14532d;
        font-weight: 700;
    }

    .st-key-page_navigation label[data-selected="true"] p { color: #14532d; }

    .st-key-page_navigation label > div > div:first-child { display: none; }

    .st-key-page_navigation label[data-focus-visible="true"] {
        outline: 2px solid #166534;
        outline-offset: 2px;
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

    @media (max-width: 760px) {
        .st-key-page_banner { padding: 1.1rem; min-height: 140px; }
        .st-key-prediction_layout [data-testid="stHorizontalBlock"]:has(.st-key-vehicle_inputs) {
            flex-direction: column;
        }
        .st-key-prediction_layout [data-testid="stHorizontalBlock"]:has(.st-key-vehicle_inputs) > [data-testid="stColumn"] {
            width: 100%;
            flex: 1 1 100%;
        }
    }
</style>
""")


def page_header(title: str, description: str):
    """Render the same native text banner on every page; no image is required."""
    with st.container(key="page_banner"):
        st.caption("السوق الفلسطيني · أسعار السيارات المستعملة")
        st.title(title)
        st.markdown(description)
