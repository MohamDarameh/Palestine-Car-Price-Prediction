import sys

from paths import REPO_ROOT

# Streamlit Cloud may put only app/ on the import path. Bootstrap once, before
# importing pages; shared modules and saved pipelines also need the src package.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from pages import data_exploration, home, prediction, results
from styles import apply_styles
from deployment import prepare_assets

st.set_page_config(
    page_title="توقّع أسعار السيارات في فلسطين",
    layout="wide",
)

apply_styles()
prepare_assets()

st.session_state.setdefault("submitted_specs", None)

with st.sidebar:
    st.header("🚗 توقّع أسعار السيارات")
    selected_page = st.radio(
        "التنقّل بين الصفحات",
        ["الرئيسية", "استكشاف البيانات", "الموديلات والنتائج", "توقّع السعر"],
        key="page_navigation",
        label_visibility="collapsed",
        width="stretch",
    )

pages = {
    "الرئيسية": home.render,
    "استكشاف البيانات": data_exploration.render,
    "الموديلات والنتائج": results.render,
    "توقّع السعر": prediction.render,
}
pages[selected_page]()
