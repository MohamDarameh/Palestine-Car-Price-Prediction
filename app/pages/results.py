"""Report absent evaluation artifacts without guessing their future schema."""

import pandas as pd
import streamlit as st

import paths


MODEL_NAMES = [
    "الانحدار الخطي (Linear Regression)",
    "شجرة القرار (Decision Tree)",
    "الغابة العشوائية (Random Forest)",
    "إكس جي بوست (XGBoost)",
    "انحدار المتجهات الداعمة (SVR)",
]


def artifact_files():
    # Rescan on every rerun so newly delivered artifacts cannot be hidden by caching.
    return [
        path for directory in (paths.project_path("reports"), paths.project_path("models"))
        if directory.exists() for path in directory.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    ]


def render():
    st.title("الموديلات والنتائج")
    st.markdown("النماذج المخطّطة لتقدير أسعار السيارات ونتائج تقييمها عند جاهزيتها.")
    files = artifact_files()
    if files:
        st.warning(
            "توجد ملفات في مجلدات التقارير أو النماذج، لكن صيغة نتائج التقييم "
            "ومخطط بياناتها لم يُعتمدا في المشروع بعد. يلزم توثيقهما قبل عرض القيم."
        )
    else:
        st.info("لا توجد حاليًا ملفات نتائج تقييم؛ ستُضاف النتائج لاحقًا.")

    with st.container(border=True):
        st.subheader("النماذج المخطّطة")
        st.dataframe(
            pd.DataFrame({
                "النموذج": MODEL_NAMES,
                "حالة النتائج": ["غير متاح"] * len(MODEL_NAMES),
            }),
            hide_index=True,
            alt="النماذج الخمسة المخطّطة لتقدير الأسعار؛ لا تتوفر نتائج تقييم محفوظة لها بعد.",
        )
    with st.container(border=True):
        st.subheader("مقارنة الأداء")
        st.caption("ستظهر مقارنة MAE وRMSE بالشيكل وR² بعد توفر النتائج المعتمدة.")
        st.markdown("**التحقق المتقاطع:** نتائج المتوسط والتباين ستُضاف لاحقًا.")
        st.markdown("**الاختبار النهائي:** نتائج الاختبار ستُضاف لاحقًا بصورة منفصلة.")
        st.info("لم يُحدَّد نموذج مختار؛ يلزم توفر نتائج التحقق أولًا.")
    with st.container(border=True):
        st.subheader("أهمية الخصائص")
        st.info("لا يوجد ملف معتمد لأهمية الخصائص حاليًا؛ ستُضاف عند جاهزيتها.")
