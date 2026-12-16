import sys

import streamlit as st

from paths import REPO_ROOT

# Streamlit adds app/ to imports; add the repository once for shared src modules.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pages import data_exploration, home, prediction, results
from styles import apply_styles

st.set_page_config(
    page_title="Car Price Prediction in Palestine",
    layout="wide",
)

apply_styles()

st.session_state.setdefault("submitted_specs", None)
st.session_state.setdefault("prediction_errors", [])

# A saved navigation value from the earlier language must remain selectable.
navigation_pages = ["Home", "Data Exploration", "Models & Results", "Predict Price"]
if st.session_state.get("page_navigation", "Home") not in navigation_pages:
    st.session_state.page_navigation = "Home"

with st.sidebar:
    st.header("🚗 Car Price Prediction")
    selected_page = st.radio(
        "Page navigation",
        navigation_pages,
        key="page_navigation",
        label_visibility="collapsed",
        width="stretch",
    )

pages = {
    "Home": home.render,
    "Data Exploration": data_exploration.render,
    "Models & Results": results.render,
    "Predict Price": prediction.render,
}
pages[selected_page]()
