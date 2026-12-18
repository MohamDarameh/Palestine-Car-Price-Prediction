import streamlit as st

from pages import data_exploration, home, prediction, results
from styles import apply_styles

st.set_page_config(
    page_title="توقّع أسعار السيارات في فلسطين",
    layout="wide",
)

apply_styles()

# This snapshot survives page changes independently of the editable widgets.
st.session_state.setdefault("submitted_specs", None)

with st.sidebar:
    st.header("🚗 توقّع أسعار السيارات")
    selected_page = st.radio(
        "التنقّل بين الصفحات",
        [
            "الرئيسية",
            "استكشاف البيانات",
            "الموديلات والنتائج",
            "توقّع السعر",
        ],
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
