"""Report absent evaluation artifacts without guessing their future schema."""

import pandas as pd
import streamlit as st

import paths
from styles import page_header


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
    page_header("الموديلات والنتائج", "مقارنة أداء نماذج تقدير الأسعار وقراءة نتائجها عند جاهزيتها.")
    files = artifact_files()
    if files:
        st.warning("توجد ملفات نتائج قيد التحقق؛ ستظهر القيم بعد اعتمادها.")
    else:
        st.info("لا توجد حاليًا ملفات نتائج تقييم؛ ستُضاف النتائج لاحقًا.")

    with st.container(border=True, key="card_model_comparison"):
        st.subheader("مقارنة النماذج", icon=":material/layers:")
        cv_tab, test_tab = st.tabs(["التحقق المتقاطع", "الاختبار النهائي"])
        for tab, stage in ((cv_tab, "cv"), (test_tab, "test")):
            with tab:
                st.caption(
                    "متوسط المقاييس وتباينها غير متاحين بعد."
                    if stage == "cv" else "نتائج الاختبار النهائي غير متاحة بعد."
                )
                st.dataframe(
                    pd.DataFrame({
                        "النموذج": MODEL_NAMES,
                        "MAE (شيكل)": ["غير متاح"] * len(MODEL_NAMES),
                        "RMSE (شيكل)": ["غير متاح"] * len(MODEL_NAMES),
                        "R²": ["غير متاح"] * len(MODEL_NAMES),
                    }),
                    key=f"results_{stage}", hide_index=True,
                    alt="مقاييس النماذج الخمسة المخطّطة لتقدير الأسعار؛ النتائج غير متاحة حاليًا.",
                )
        st.info("لم يُحدَّد نموذج مختار؛ يلزم توفر نتائج التحقق أولًا.")
    with st.container(key="results_charts"):
        performance, importance = st.columns(2)
        with performance.container(border=True, key="card_performance"):
            st.subheader("مقارنة الأداء", icon=":material/bar_chart:")
            st.caption("سيظهر رسم مقارنة الأداء عند توفر نتائج التقييم.")
        with importance.container(border=True, key="card_importance"):
            st.subheader("أهمية الخصائص", icon=":material/tune:")
            st.info("لا يوجد ملف معتمد لأهمية الخصائص حاليًا؛ ستُضاف عند جاهزيتها.")
