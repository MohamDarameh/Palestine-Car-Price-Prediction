import numpy as np
import pandas as pd
import streamlit as st

from paths import project_path
from styles import page_header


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


def clean_fields(train):
    train = train.copy()
    for field in ("make", "model", "fuel_type"):
        train[field] = train[field].astype("string").str.strip().replace("", pd.NA)
    years = pd.to_numeric(train["model_year"], errors="coerce")
    train["model_year"] = years.where(years.between(1886, 2027) & years.mod(1).eq(0))
    prices = pd.to_numeric(train[PRICE], errors="coerce")
    train[PRICE] = prices.where(np.isfinite(prices) & prices.gt(0))
    return train


def render():
    page_header("استكشاف البيانات", "إحصاءات أسعار العرض ومواصفات السيارات في مجموعة التدريب.")
    source = st.selectbox("مجموعة البيانات", (TEAM, DEMO), key="eda_dataset")
    demo = source == DEMO
    if demo:
        path = project_path("examples", "smoke_test_cars.csv")
    else:
        path = project_path("data", "processed", "palestine_cars_70_30.csv")
        if not path.is_file():
            st.info("ضع ملف التقسيم المحلي المعتمد في data/processed/palestine_cars_70_30.csv أو اختر البيانات التجريبية.")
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
    train = clean_fields(train)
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
        st.caption("يحسب متوسط السعر والوسيط من الأسعار الصالحة فقط. سنة الصنع لازم تكون سنة كاملة من 1886 إلى 2027.")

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


def show_importance():
    st.subheader("أهمية الخصائص في نموذج SVR")
    data = pd.DataFrame({
        "الخاصية": [FEATURES[feature] for feature in IMPORTANCE],
        "زيادة متوسط الخطأ (شيكل)": list(IMPORTANCE.values()),
    })
    st.bar_chart(data, x="زيادة متوسط الخطأ (شيكل)", y="الخاصية", horizontal=True, sort=False)
    st.caption("قِسنا زيادة متوسط الخطأ بعد خلط كل خاصية لوحدها في طيّات التحقق على بيانات الفريق. سنة الصنع كان إلها أكبر أثر.")
