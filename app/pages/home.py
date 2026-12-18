"""Project introduction and entry point to the existing prediction page."""

import streamlit as st

from styles import page_header


def open_page(page):
    st.session_state.page_navigation = page


def open_prediction():
    # Callbacks run before the sidebar radio is rendered on the next rerun.
    open_page("توقّع السعر")


def render():
    page_header(
        "🚗 توقّع أسعار السيارات في فلسطين",
        "نظام لتقدير أسعار العرض للسيارات المستعملة في السوق الفلسطيني "
        "باستخدام التعلّم الآلي.",
    )
    with st.container(horizontal_alignment="right"):
        st.button(
            "قدّر سعر سيارتك",
            type="primary",
            key="open_prediction",
            on_click=open_prediction,
            icon=":material/directions_car:",
        )

    st.caption("اختر أحد النماذج الخمسة لتقدير سعر العرض. النموذج الافتراضي هو SVR.")
    st.subheader("ثلاث خطوات بسيطة")
    steps = (
        (
            "١ · اختر المواصفات",
            "حدّد الشركة والموديل وسنة الصنع ونوع الوقود.",
            ":material/tune:",
        ),
        (
            "٢ · اطلب التقدير",
            "اضغط «توقّع السعر» للتحقق من المواصفات وإرسالها.",
            ":material/touch_app:",
        ),
        (
            "٣ · شاهد النتيجة",
            "شاهد التقدير عند جاهزية النموذج، مع ملخص مواصفاتك.",
            ":material/sell:",
        ),
    )

    with st.container(key="home_steps"):
        columns = st.columns(3)
        for index, (title, description, icon) in enumerate(steps):
            with columns[index].container(
                border=True,
                height="stretch",
                key=f"card_step_{index}",
            ):
                st.subheader(title, icon=icon)
                st.markdown(description)

    st.subheader("اكتشف بقية التطبيق")
    with st.container(key="home_links"):
        columns = st.columns(2)
        for column, title, description, label, key, icon in (
            (
                columns[0],
                "استكشاف البيانات",
                "شاهد توزيع أسعار العرض ونوع الوقود والأسعار حسب سنة الصنع.",
                "استكشف البيانات",
                "open_data",
                ":material/bar_chart:",
            ),
            (
                columns[1],
                "الموديلات والنتائج",
                "قارن أخطاء النماذج واطّلع على إعدادات التدريب.",
                "اعرض الموديلات والنتائج",
                "open_results",
                ":material/layers:",
            ),
        ):
            with column.container(border=True, height="stretch", key=f"card_{key}"):
                st.subheader(title, icon=icon)
                st.markdown(description)
                st.button(
                    label,
                    key=key,
                    on_click=open_page,
                    args=(title,),
                    width="stretch",
                )
