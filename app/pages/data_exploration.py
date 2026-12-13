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


def render():
    page_header("استكشاف البيانات", "إحصاءات أسعار العرض ومواصفات السيارات في مجموعة التدريب.")
    path = project_path("data", "processed", "palestine_cars_70_30.csv")
    if not path.is_file():
        st.info("لعرض الإحصاءات، ضع ملف التقسيم المحلي المعتمد في data/processed/palestine_cars_70_30.csv.")
        return
    try:
        cars = pd.read_csv(path, usecols=[*FEATURES, PRICE, "split"])
    except (OSError, ValueError):
        st.error("تعذّرت قراءة ملف البيانات. تحقّق من صيغة CSV والأعمدة المطلوبة.")
        return

    train = cars.loc[cars["split"].eq("train")].copy()
    if train.empty:
        st.warning("ملف التقسيم لا يحتوي على سجلات تدريب.")
        return
    parsed = pd.to_numeric(train[PRICE], errors="coerce")
    train[PRICE] = parsed.where(np.isfinite(parsed) & parsed.gt(0))
    prices = train[PRICE].dropna()

    listings, average, median = st.columns(3)
    listings.metric("إعلانات التدريب", f"{len(train):,}")
    average.metric("متوسط السعر (شيكل)", f"{prices.mean():,.0f}" if not prices.empty else "غير متاح")
    median.metric("وسيط السعر (شيكل)", f"{prices.median():,.0f}" if not prices.empty else "غير متاح")
    st.caption("المصادر: بيانات الفريق وCars4Sale.ps. الأسعار هي أسعار العرض بالشيكل.")
    summary = train[[*FEATURES, PRICE]].isna().sum().rename(index={**FEATURES, PRICE: "سعر العرض"})
    with st.expander("المدخلات والقيم المفقودة"):
        st.table(summary.rename("القيم المفقودة أو غير الصالحة").to_frame())

    if prices.empty:
        st.warning("ما في أسعار صالحة لعرض توزيع الأسعار.")
    else:
        st.subheader("توزيع أسعار العرض")
        counts, edges = np.histogram(prices, bins=12)
        ranges = [f"{low:,.2f} – {high:,.2f}" for low, high in zip(edges[:-1], edges[1:])]
        histogram = pd.DataFrame({"نطاق السعر (شيكل)": ranges, "عدد الإعلانات": counts})
        st.bar_chart(histogram, x="نطاق السعر (شيكل)", y="عدد الإعلانات", sort=False)

    st.subheader("عدد الإعلانات حسب نوع الوقود")
    fuels = train["fuel_type"].value_counts()
    if fuels.empty:
        st.info("نوع الوقود غير متاح في بيانات التدريب.")
    else:
        st.bar_chart(fuels.rename("عدد الإعلانات"), sort=False)

    st.subheader("وسيط السعر حسب سنة الصنع")
    train["model_year"] = pd.to_numeric(train["model_year"], errors="coerce")
    by_year = train.groupby("model_year")[PRICE].agg(["count", "median"])
    by_year = by_year.loc[by_year["count"].ge(20)]
    if by_year.empty:
        st.info("لا توجد سنة فيها 20 سعرًا صالحًا على الأقل.")
    else:
        st.line_chart(by_year["median"].rename("وسيط سعر العرض (شيكل)"))
        st.caption("يعرض الرسم السنوات اللي فيها 20 إعلانًا على الأقل بسعر صالح.")
