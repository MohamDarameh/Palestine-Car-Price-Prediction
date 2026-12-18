import streamlit as st

from pages.inference import DEFAULT_ESTIMATOR, ESTIMATORS, predict_price, predict_interval
from demo_catalog import (
    vehicle_catalog,
    FUEL_LABELS,
    MAKE_LABELS,
    MAX_MODEL_YEAR,
    MIN_MODEL_YEAR,
)
from styles import page_header


def validate_specifications(catalog, make, model, model_year, fuel_type):
    """Collect input errors without changing the last valid submitted vehicle."""
    errors = []
    models = catalog.models
    fuels = catalog.fuels.get((make, model), ())

    if make not in models:
        errors.append("يرجى اختيار الشركة المصنّعة.")

    if model not in models.get(make, ()):
        errors.append("يرجى اختيار موديل متوافق مع الشركة المصنّعة.")

    if type(model_year) is not int:
        errors.append(
            f"يرجى إدخال سنة صنع صحيحة بين {MIN_MODEL_YEAR} و{MAX_MODEL_YEAR}."
        )
    elif not MIN_MODEL_YEAR <= model_year <= MAX_MODEL_YEAR:
        errors.append(
            f"يرجى إدخال سنة صنع صحيحة بين {MIN_MODEL_YEAR} و{MAX_MODEL_YEAR}."
        )

    if fuel_type not in fuels:
        errors.append("يرجى اختيار نوع الوقود.")

    if errors:
        return errors

    try:
        catalog.validate(make, model, model_year, fuel_type)
    except ValueError as error:
        errors.append(str(error))

    return errors


def render_inputs():
    try:
        catalog = vehicle_catalog()
    except ValueError as exc:
        st.warning(str(exc))
        return

    models = catalog.models

    with st.container(border=True, key="vehicle_inputs"):
        st.subheader("مواصفات السيارة")
        estimator = st.selectbox(
            "نموذج التنبؤ بالسعر", list(ESTIMATORS), key="price_estimator", persist_state="session",
        )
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

        pair = make, model
        fuels = catalog.fuels.get(pair, ())
        if st.session_state.get("vehicle_fuel") not in fuels:
            st.session_state.vehicle_fuel = None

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
            options=fuels,
            disabled=not fuels,
            index=None,
            format_func=FUEL_LABELS.get,
            placeholder="اختر نوع الوقود",
            key="vehicle_fuel",
            persist_state="session",
        )

        if pair in catalog.years:
            years = "، ".join(map(str, catalog.years[pair]))
            right.caption(f"سنوات الصنع الواردة في التدريب: {years}")
        st.caption(
            f"نموذج {estimator} · السعر بالشيكل · سنة الصنع من {MIN_MODEL_YEAR} إلى {MAX_MODEL_YEAR}."
        )

        with st.container(horizontal_alignment="right"):
            submit_clicked = st.button(
                "توقّع السعر",
                type="primary",
                key="submit_specs",
                width="stretch",
                icon=":material/directions_car:",
            )

        if not submit_clicked:
            return

        errors = validate_specifications(catalog, make, model, model_year, fuel_type)
        for message in errors:
            st.error(message)

        if errors:
            return

        # Editing widgets later must not change this submitted snapshot.
        st.session_state.submitted_estimator = estimator
        st.session_state.submitted_specs = {
            "make": make,
            "model": model,
            "model_year": model_year,
            "fuel_type": fuel_type,
        }


def display_price(price):
    rounded = int((price + 500) // 1000) * 1000
    return f"{rounded:,} ₪" if rounded else "أقل من 1,000 ₪"


def render_support(support):
    labels = {
        "strong": "قوي — تتكرر المواصفات نفسها وتتوفر إعلانات مشابهة كثيرة.",
        "moderate": "متوسط — ظهرت المواصفات نفسها وتتوفر عدة إعلانات مشابهة.",
        "limited": "محدود — المواصفات غائبة أو عدد الإعلانات المشابهة قليل.",
        "insufficient": "غير كافٍ — السنة خارج النطاق أو لا توجد إعلانات مشابهة.",
    }
    st.markdown(f"**دعم بيانات التدريب** · {labels[support.level]}")
    st.write(f"عدد الإعلانات المشابهة: {support.nearby:,} (نفس الشركة والموديل والوقود في سنة الصنع أو خلال سنتين قبلها أو بعدها).")
    year_status = "داخل" if support.in_range else "خارج"
    st.caption(f"سنة الصنع {year_status} نطاق السنوات المسجّلة لهذا الموديل. "
               f"عدد الإعلانات المطابقة تمامًا: {support.exact:,}.")
    st.caption(f"لنفس الشركة والموديل: {support.pair:,} إعلانًا، منها {support.same_fuel:,} بنفس الوقود. "
               "هذه الأعداد متداخلة وتقيس توفر البيانات فقط، ولا تضمن دقة التقدير.")


def render_result():
    with st.container(border=True, key="price_card"):
        st.subheader("السعر التقديري", icon=":material/sell:")
        if st.session_state.submitted_specs is None:
            st.subheader("بانتظار المواصفات")
            st.markdown("أدخل المواصفات واضغط توقّع السعر.")
        else:
            estimator = st.session_state.get("submitted_estimator", DEFAULT_ESTIMATOR)
            st.caption(f"نموذج التنبؤ المستخدم: {estimator}")
            if estimator == DEFAULT_ESTIMATOR and st.checkbox("عرض نموذج تجريبي منفصل مع نطاق تنبؤ"):
                st.warning("استهدفنا تغطية ٩٠٪ من مجموعات السيارات الجديدة. شمل النطاق كل الإعلانات في ٨٨٫٣٪ من مجموعات الاختبار. لا يضمن ذلك سعر سيارة بعينها.")
                st.caption("شمل النطاق ٧٤٪ فقط من الإعلانات ذات المواصفات غير المشاهدة عند التدريب، و٦١٪ فقط من الإعلانات بسعر ٢٠٠ ألف شيكل أو أكثر.")
                try:
                    point, low, high = predict_interval(**st.session_state.submitted_specs, on_warning=st.warning)
                except (OSError, ValueError, ImportError):
                    st.warning("تعذّر التحقق من النموذج التجريبي أو المواصفات. ألغِ الخيار للعودة إلى النموذج المعتمد.")
                else:
                    import math
                    st.metric("سعر العرض التجريبي بالشيكل", display_price(point))
                    st.write(f"نطاق سعر العرض من {math.floor(low):,} إلى {math.ceil(high):,} شيكل")
                    st.caption("النطاق لسعر إعلان جديد، وليس فاصل ثقة لمتوسط الأسعار أو تقديراً لسعر البيع النهائي.")
                    st.caption("الأعداد أدناه لمجموعة التدريب الكاملة. استُخدم جزء منها فقط لتدريب النموذج التجريبي والباقي لمعايرة النطاق.")
                    render_support(vehicle_catalog().support(**st.session_state.submitted_specs))
                return
            try:
                support = vehicle_catalog().support(**st.session_state.submitted_specs)
                price = predict_price(**st.session_state.submitted_specs, estimator=estimator, on_warning=st.warning)
            except FileNotFoundError:
                st.warning(f"ملف نموذج {estimator} غير متوفر. ضع {ESTIMATORS[estimator]}.joblib في مجلد models.")
            except (OSError, ValueError, ImportError):
                st.warning("تعذّر التقدير. تحقّق من نسخة النموذج ومواصفات السيارة.")
            else:
                st.metric("سعر العرض التقديري لأقرب ألف شيكل", display_price(price))
                st.caption("هذا تقدير لسعر الإعلان، وقد يختلف عن سعر البيع الفعلي.")
                render_support(support)
        st.caption("قراءة العدّاد وحالة السيارة وسجل الحوادث غير متاحة للنموذج.")


def render_summary():
    with st.container(border=True, key="summary_card"):
        st.subheader("ملخص المواصفات", icon=":material/format_list_bulleted:")
        submitted = st.session_state.submitted_specs

        if submitted is None:
            st.caption("ستظهر هنا مواصفات آخر إرسال صالح.")
        else:
            st.caption("آخر مواصفات أرسلتها بنجاح")
            st.markdown(
                f"**الشركة المصنّعة:** {MAKE_LABELS.get(submitted['make'], submitted['make'])}"
            )
            st.markdown(f"**موديل السيارة:** {submitted['model']}")
            st.markdown(f"**سنة الصنع:** {submitted['model_year']}")
            st.markdown(f"**نوع الوقود:** {FUEL_LABELS[submitted['fuel_type']]}")


def render():
    page_header(
        "🚗 قدّر سعر سيارتك",
        "أدخل مواصفات السيارة لمعرفة سعرها التقديري.",
    )

    # First in the DOM is the right-hand input card; it stacks first on mobile.
    with st.container(key="prediction_layout"):
        input_column, result_column = st.columns([1.05, 1], gap="medium")

        with input_column:
            render_inputs()

        with result_column:
            render_result()
            render_summary()
