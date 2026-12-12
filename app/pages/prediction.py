import streamlit as st

from demo_catalog import (
    DEMO_MODELS,
    FUEL_LABELS,
    MAKE_LABELS,
    MAX_MODEL_YEAR,
    MIN_MODEL_YEAR,
)


def render():
    st.title("🚗 قدّر سعر سيارتك")
    st.markdown("أدخل مواصفات السيارة لمعرفة سعرها التقديري.")
    st.caption(
        "خيارات السيارات والوقود أمثلة تجريبية مؤقتة، ولا تمثّل بيانات المشروع الفعلية. "
        f"نطاق سنة الصنع مؤقت: من {MIN_MODEL_YEAR} إلى {MAX_MODEL_YEAR}."
    )

    with st.container(border=True, key="vehicle_inputs"):
        st.subheader("مواصفات السيارة")
        right, left = st.columns(2)
        make = right.selectbox(
            "الشركة المصنّعة",
            options=list(DEMO_MODELS),
            index=None,
            format_func=MAKE_LABELS.get,
            placeholder="اختر الشركة المصنّعة",
            key="vehicle_make",
            persist_state="session",
        )
        model_options = DEMO_MODELS.get(make, ())
        # Reset before rendering the model widget, using the new manufacturer's options.
        if (
            st.session_state.get("vehicle_model") is not None
            and st.session_state.vehicle_model not in model_options
        ):
            st.session_state.vehicle_model = None
        model = left.selectbox(
            "موديل السيارة",
            options=model_options,
            index=None,
            disabled=make is None,
            placeholder="اختر الموديل" if make else "اختر الشركة المصنّعة أولًا",
            key="vehicle_model",
            persist_state="session",
        )
        model_year = right.number_input(
            "سنة الصنع",
            min_value=MIN_MODEL_YEAR,
            max_value=MAX_MODEL_YEAR,
            value=None,
            step=1,
            placeholder="أدخل سنة الصنع",
            key="vehicle_year",
            persist_state="session",
        )
        fuel_type = left.selectbox(
            "نوع الوقود",
            options=list(FUEL_LABELS),
            index=None,
            format_func=FUEL_LABELS.get,
            placeholder="اختر نوع الوقود",
            key="vehicle_fuel",
            persist_state="session",
        )

        with st.container(horizontal_alignment="right"):
            submit_clicked = st.button("توقّع السعر", type="primary", key="submit_specs")
        if submit_clicked:
            errors = []
            if make not in DEMO_MODELS:
                errors.append("يرجى اختيار الشركة المصنّعة.")
            if model not in DEMO_MODELS.get(make, ()):
                errors.append("يرجى اختيار موديل متوافق مع الشركة المصنّعة.")
            if (
                type(model_year) is not int
                or not MIN_MODEL_YEAR <= model_year <= MAX_MODEL_YEAR
            ):
                errors.append(
                    f"يرجى إدخال سنة صنع صحيحة بين {MIN_MODEL_YEAR} و{MAX_MODEL_YEAR}."
                )
            if fuel_type not in FUEL_LABELS:
                errors.append("يرجى اختيار نوع الوقود.")
            for message in errors:
                st.error(message)
            if not errors:
                # Independent snapshot: editing widgets never changes the last submission.
                st.session_state.submitted_specs = {
                    "make": make,
                    "model": model,
                    "model_year": model_year,
                    "fuel_type": fuel_type,
                }

    with st.container(border=True):
        st.subheader("السعر التقديري")
        submitted = st.session_state.submitted_specs
        if submitted is None:
            st.markdown("أدخل المواصفات واضغط توقّع السعر.")
        else:
            st.markdown("التوقّع غير متاح حاليًا؛ لم يتم ربط النموذج المدرّب بعد.")
            st.subheader("ملخص المواصفات")
            st.caption("مواصفات آخر إرسال صالح؛ لا يتغيّر الملخص إلا عند إرسال مواصفات صالحة جديدة.")
            st.markdown(f"**الشركة المصنّعة:** {MAKE_LABELS[submitted['make']]}")
            st.markdown(f"**موديل السيارة:** {submitted['model']}")
            st.markdown(f"**سنة الصنع:** {submitted['model_year']}")
            st.markdown(f"**نوع الوقود:** {FUEL_LABELS[submitted['fuel_type']]}")
