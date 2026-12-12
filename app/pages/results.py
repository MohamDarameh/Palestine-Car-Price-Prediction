"""Navigation handoff for the training/models page owned by PAL-23.

PAL-24's per-car prediction result and specification summary stay in prediction.py.
"""

import streamlit as st

from styles import page_header


def render():
    page_header("الموديلات والنتائج", "نتائج تقييم نماذج تقدير أسعار السيارات.")
    st.info("صفحة الموديلات ونتائج التقييم قيد الإعداد؛ ستُربط هنا عند جاهزيتها.")
