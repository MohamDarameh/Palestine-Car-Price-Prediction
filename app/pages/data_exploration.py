import numpy as np
import pandas as pd
import streamlit as st

from paths import project_path
from styles import page_header
from src.deployment_assets import BUNDLE, EXPLORATION, bundle_path, load_reference, validate_exploration


FEATURES = {
    "make": "الشركة المصنّعة",
    "model": "الموديل",
    "model_year": "سنة الصنع",
    "fuel_type": "نوع الوقود",
}
PRICE = "asking_price_ils"
TEAM = "بيانات الفريق"
DEMO = "بيانات تجريبية"
IMPORTANCE = {
    "model_year": 20243.27,
    "make": 15579.72,
    "model": 12386.54,
    "fuel_type": 2523.56,
}


def render():
    page_header("استكشاف البيانات", "إحصاءات أسعار العرض ومواصفات السيارات في مجموعة التدريب.")
    source = st.selectbox("مجموعة البيانات", (TEAM, DEMO), key="eda_dataset")
    demo = source == DEMO
    reference = bundle_path(project_path(), EXPLORATION)
    if not demo and reference.is_file():
        try:
            summary = validate_exploration(load_reference(reference, "exploration"))
            render_aggregates(summary)
        except (OSError, ValueError, KeyError, TypeError):
            st.warning("تعذّر تحميل الإحصاءات المجمّعة. يرجى تحديث ملفات العرض.")
        show_importance()
        return
    if not demo and project_path(BUNDLE).exists():
        st.info("الإحصاءات المجمّعة غير متاحة حاليًا.")
        show_importance()
        return
    if demo:
        path = project_path("examples", "smoke_test_cars.csv")
    else:
        path = project_path("data", "processed", "palestine_cars_70_30.csv")
        if not path.is_file():
            st.info("الإحصاءات غير متاحة حاليًا. يمكن عرض البيانات التجريبية مؤقتًا.")
            show_importance()
            return
    try:
        columns = [*FEATURES, PRICE]
        cars = pd.read_csv(path, usecols=columns if demo else columns + ["split"])
    except (OSError, ValueError):
        st.error("تعذّرت قراءة ملف البيانات. تحقّق من صيغة CSV والأعمدة المطلوبة.")
        show_importance()
        return

    train = cars if demo else cars.loc[cars["split"].eq("train")].copy()
    if train.empty:
        st.warning("مجموعة البيانات لا تحتوي على سجلات للعرض.")
        show_importance()
        return
    parsed = pd.to_numeric(train[PRICE], errors="coerce")
    train[PRICE] = parsed.where(np.isfinite(parsed) & parsed.gt(0))
    prices = train[PRICE].dropna()

    listings, average, median = st.columns(3)
    listings.metric("إعلانات تجريبية" if demo else "إعلانات التدريب", f"{len(train):,}")
    average.metric("متوسط السعر (شيكل)", f"{prices.mean():,.0f}" if not prices.empty else "غير متاح")
    median.metric("وسيط السعر (شيكل)", f"{prices.median():,.0f}" if not prices.empty else "غير متاح")
    if demo:
        st.caption("عشر سجلات خيالية لشرح الرسوم. نتائج النماذج المعروضة في التطبيق تخص بيانات الفريق.")
    else:
        st.caption("الرسوم مبنية على تدريب الفريق من بياناته وCars4Sale.ps. الهدف هو سعر العرض بالشيكل.")
    summary = train[[*FEATURES, PRICE]].isna().sum().rename(index={**FEATURES, PRICE: "سعر العرض"})
    with st.expander("المدخلات والقيم المفقودة"):
        st.table(summary.rename("القيم المفقودة أو غير الصالحة").to_frame(), alt="عدد القيم المفقودة أو غير الصالحة لكل حقل.")

    if prices.empty:
        st.warning("ما في أسعار صالحة لعرض توزيع الأسعار.")
    else:
        st.subheader("توزيع أسعار العرض")
        counts, edges = np.histogram(prices, bins=12)
        ranges = [f"{low:,.2f} – {high:,.2f}" for low, high in zip(edges[:-1], edges[1:])]
        histogram = pd.DataFrame({"نطاق السعر (شيكل)": ranges, "عدد الإعلانات": counts})
        st.bar_chart(histogram, x="نطاق السعر (شيكل)", y="عدد الإعلانات", sort=False, alt="عدد الإعلانات في كل نطاق من أسعار العرض بالشيكل.")

    st.subheader("عدد الإعلانات حسب نوع الوقود")
    fuels = train["fuel_type"].value_counts()
    if fuels.empty:
        st.info("نوع الوقود غير متاح في بيانات التدريب.")
    else:
        st.bar_chart(fuels.rename("عدد الإعلانات"), sort=False, alt="عدد الإعلانات لكل نوع من الوقود.")

    st.subheader("وسيط السعر حسب سنة الصنع")
    train["model_year"] = pd.to_numeric(train["model_year"], errors="coerce")
    by_year = train.groupby("model_year")[PRICE].agg(["count", "median"])
    if not demo:
        by_year = by_year.loc[by_year["count"].ge(20)]
    if by_year.empty:
        st.info("لا توجد سنة فيها 20 سعرًا صالحًا على الأقل.")
    else:
        st.line_chart(by_year["median"].rename("وسيط سعر العرض (شيكل)"), alt="وسيط سعر العرض بالشيكل لكل سنة صنع معروضة.")
        if not demo:
            st.caption("يعرض الرسم السنوات اللي فيها 20 إعلانًا على الأقل بسعر صالح.")

    show_importance()


def render_aggregates(summary):
    prices = summary["prices"]
    listings, average, median = st.columns(3)
    listings.metric("إعلانات التدريب", f"{summary['train_rows']:,}")
    average.metric("متوسط السعر (شيكل)", f"{prices['mean']:,.0f}" if prices["mean"] is not None else "غير متاح")
    median.metric("وسيط السعر (شيكل)", f"{prices['median']:,.0f}" if prices["median"] is not None else "غير متاح")
    features, price_range = st.columns(2)
    features.metric("عدد خصائص التنبؤ", str(summary["feature_count"]))
    price_range.metric("نطاق أسعار العرض (شيكل)",
                       f"{prices['min']:,.0f} – {prices['max']:,.0f}" if prices["valid_count"] else "غير متاح")
    st.caption("ملخّصات مجموعة التدريب المعتمدة فقط. لا تُعرض سجلات الإعلانات الأصلية.")
    with st.expander("المدخلات والقيم المفقودة"):
        missing = pd.Series(summary["missing"]).rename(index={**FEATURES, PRICE: "سعر العرض"})
        st.table(missing.rename("القيم المفقودة أو غير الصالحة").to_frame(), alt="عدد القيم المفقودة أو غير الصالحة لكل حقل.")
    st.subheader("ملخّص حسب الشركة المصنّعة")
    manufacturers = pd.DataFrame(summary["manufacturers"]).rename(columns={"make": "الشركة المصنّعة", "count": "عدد الإعلانات"})
    if manufacturers.empty:
        st.info("ملخّص الشركات غير متاح.")
    else:
        st.dataframe(manufacturers, hide_index=True, alt="أعداد إعلانات التدريب حسب الشركة، دون سجلات فردية.")
    st.subheader("توزيع أسعار العرض")
    if not summary["histogram"]:
        st.info("لا تتوفر أسعار صالحة لعرض التوزيع.")
    else:
        histogram = pd.DataFrame({
            "نطاق السعر (شيكل)": [f"{row['low']:,.2f} – {row['high']:,.2f}" for row in summary["histogram"]],
            "عدد الإعلانات": [row["count"] for row in summary["histogram"]],
        })
        st.bar_chart(histogram, x="نطاق السعر (شيكل)", y="عدد الإعلانات", sort=False,
                     alt="عدد إعلانات التدريب في كل نطاق من أسعار العرض بالشيكل.")
    st.subheader("عدد الإعلانات حسب نوع الوقود")
    fuels = pd.DataFrame(summary["fuels"]).rename(columns={"fuel_type": "نوع الوقود", "count": "عدد الإعلانات"})
    if fuels.empty:
        st.info("ملخّص الوقود غير متاح.")
    else:
        st.bar_chart(fuels, x="نوع الوقود", y="عدد الإعلانات", sort=False,
                     alt="عدد إعلانات التدريب لكل نوع وقود.")
    st.subheader("وسيط السعر حسب سنة الصنع")
    if not summary["by_year"]:
        st.info("لا توجد سنة فيها 20 سعرًا صالحًا على الأقل.")
    else:
        years = pd.DataFrame(summary["by_year"]).rename(columns={"model_year": "سنة الصنع", "median": "وسيط سعر العرض (شيكل)"})
        st.line_chart(years, x="سنة الصنع", y="وسيط سعر العرض (شيكل)",
                      alt="وسيط أسعار التدريب حسب سنة الصنع للسنوات ذات عشرين سعرًا صالحًا على الأقل.")
        st.caption("تُعرض السنوات التي فيها 20 سعرًا صالحًا على الأقل.")


def show_importance():
    st.subheader("أهمية الخصائص في نموذج SVR")
    data = pd.DataFrame({
        "الخاصية": [FEATURES[feature] for feature in IMPORTANCE],
        "زيادة متوسط الخطأ (شيكل)": list(IMPORTANCE.values()),
    })
    st.bar_chart(data, x="زيادة متوسط الخطأ (شيكل)", y="الخاصية", horizontal=True, sort=False,
                 alt="زيادة خطأ SVR عند خلط كل خاصية؛ سنة الصنع هي الأعلى.")
    st.caption("نتائج PAL-21 من بيانات تدريب الفريق. خلط سنة الصنع رفع الخطأ أكثر من أي خاصية ثانية.")
