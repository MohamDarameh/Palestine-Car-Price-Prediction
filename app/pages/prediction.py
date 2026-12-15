import streamlit as st

from demo_catalog import (
    vehicle_catalog,
    FUEL_LABELS,
    MAKE_LABELS,
    MAX_MODEL_YEAR,
    MIN_MODEL_YEAR,
)
from styles import page_header
from pages.inference import predict_price, predict_interval


def render_inputs():
    models = vehicle_catalog()
    with st.container(border=True, key="vehicle_inputs"):
        st.subheader("مواصفات السيارة")
        right, left = st.columns(2)
        make = right.selectbox(
            "الشركة المصنّعة",
            options=list(models),
            index=None,
            format_func=lambda name: MAKE_LABELS.get(name, name),
            placeholder="اختر الشركة المصنّعة",
            key="vehicle_make",
            persist_state="session",
        )
        model_options = models.get(make, ())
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

        st.caption(
            f"نموذج SVR · السعر بالشيكل · سنة الصنع من {MIN_MODEL_YEAR} إلى {MAX_MODEL_YEAR}."
        )

        with st.container(horizontal_alignment="right"):
            submit_clicked = st.button(
                "توقّع السعر", type="primary", key="submit_specs",
                width="stretch", icon=":material/directions_car:",
            )
        if submit_clicked:
            errors = []
            if make not in models:
                errors.append("يرجى اختيار الشركة المصنّعة.")
            if model not in models.get(make, ()):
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


def render_result():
    with st.container(border=True, key="price_card"):
        st.subheader("السعر التقديري", icon=":material/sell:")
        if st.session_state.submitted_specs is None:
            st.subheader("بانتظار المواصفات")
            st.markdown("أدخل المواصفات واضغط توقّع السعر.")
        else:
            if st.checkbox("عرض نموذج تجريبي منفصل مع نطاق تنبؤ"):
                st.warning("استهدفنا تغطية ٩٠٪ من مجموعات السيارات الجديدة. شمل النطاق كل الإعلانات في ٨٨٫٣٪ من مجموعات الاختبار. لا يضمن ذلك سعر سيارة بعينها.")
                st.caption("شمل النطاق ٧٤٪ فقط من الإعلانات ذات المواصفات غير المشاهدة عند التدريب، و٦١٪ فقط من الإعلانات بسعر ٢٠٠ ألف شيكل أو أكثر.")
                try:
                    point, low, high = predict_interval(**st.session_state.submitted_specs)
                except (OSError, ValueError, ImportError):
                    st.warning("تعذّر التحقق من النموذج التجريبي أو المواصفات. ألغِ الخيار للعودة إلى النموذج المعتمد.")
                else:
                    import math
                    st.metric("سعر العرض التجريبي بالشيكل", f"{point:,.0f}")
                    st.write(f"نطاق سعر العرض من {math.floor(low):,} إلى {math.ceil(high):,} شيكل")
                    st.caption("النطاق لسعر إعلان جديد، وليس فاصل ثقة لمتوسط الأسعار أو تقديراً لسعر البيع النهائي.")
                return
            try:
                price = predict_price(**st.session_state.submitted_specs)
            except FileNotFoundError:
                st.warning("ملف النموذج غير موجود. ضع tuned_svr.joblib في مجلد models.")
            except (OSError, ValueError, ImportError):
                st.warning("تعذّر التقدير. تحقّق من نسخة النموذج ومواصفات السيارة.")
            else:
                st.metric("سعر العرض المتوقع", f"{price:,.0f} ₪")
                st.caption("التقدير لآخر مواصفات أرسلتها. قد يختلف سعر البيع الفعلي.")
        st.caption("السعر التقديري عند توفره قد يختلف حسب حالة السيارة والسوق.")


def render_summary():
    with st.container(border=True, key="summary_card"):
        st.subheader("ملخص المواصفات", icon=":material/format_list_bulleted:")
        submitted = st.session_state.submitted_specs
        if submitted is None:
            st.caption("ستظهر هنا مواصفات آخر إرسال صالح.")
        else:
            st.caption("آخر مواصفات أرسلتها بنجاح")
            st.markdown(f"**الشركة المصنّعة:** {MAKE_LABELS.get(submitted['make'], submitted['make'])}")
            st.markdown(f"**موديل السيارة:** {submitted['model']}")
            st.markdown(f"**سنة الصنع:** {submitted['model_year']}")
            st.markdown(f"**نوع الوقود:** {FUEL_LABELS[submitted['fuel_type']]}")


def render():
    page_header("🚗 قدّر سعر سيارتك", "أدخل مواصفات السيارة لمعرفة سعرها التقديري.")
    # First in the DOM is the right-hand input card; it stacks first on mobile.
    with st.container(key="prediction_layout"):
        input_column, result_column = st.columns([1.05, 1], gap="medium")
        with input_column:
            render_inputs()
        with result_column:
            render_result()
            render_summary()
