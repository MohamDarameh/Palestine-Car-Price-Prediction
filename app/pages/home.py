"""Project introduction and entry point to the existing prediction page."""

import streamlit as st


def open_prediction():
    # Callbacks run before the sidebar radio is rendered on the next rerun.
    st.session_state.page_navigation = "توقّع السعر"


def render():
    st.title("🚗 توقّع أسعار السيارات في فلسطين")
    st.markdown(
        "نظام لتقدير أسعار العرض للسيارات المستعملة في السوق الفلسطيني "
        "باستخدام التعلّم الآلي. السعر المعروض في الإعلان قد يختلف عن سعر البيع الفعلي."
    )
    with st.container(border=True):
        st.subheader("طريقة الاستخدام")
        st.markdown("١. اختر مواصفات السيارة: الشركة، والموديل، وسنة الصنع، ونوع الوقود.")
        st.markdown("٢. اضغط «توقّع السعر».")
        st.markdown("٣. شاهد السعر التقديري عند ربط النموذج المدرّب.")
        st.caption("حاليًا يمكن إدخال المواصفات وحفظ ملخصها؛ تقدير السعر غير متاح بعد.")
        with st.container(horizontal_alignment="right"):
            st.button(
                "قدّر سعر سيارتك", type="primary", key="open_prediction",
                on_click=open_prediction,
            )
