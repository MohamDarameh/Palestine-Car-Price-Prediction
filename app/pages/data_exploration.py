"""Explore a cleaned CSV using the predictor/target names in config.yaml."""

import numpy as np
import pandas as pd
import streamlit as st
import yaml

import paths
from src.data.data_loader import fingerprint, load_data
from styles import page_header


LABELS = {
    "make": "الشركة المصنّعة", "model": "موديل السيارة",
    "model_year": "سنة الصنع", "fuel_type": "نوع الوقود",
    "asking_price_ils": "سعر العرض (شيكل)",
}


def render_statistics(listings="غير متاح", features="غير متاح", price_range="غير متاح"):
    with st.container(key="data_stats"):
        columns = st.columns(3)
        for index, (label, value) in enumerate((
            ("عدد الإعلانات", listings),
            ("خصائص التوقّع المتوفرة", features),
            ("نطاق أسعار العرض (شيكل)", price_range),
        )):
            with columns[index].container(border=True, key=f"card_stat_{index}"):
                st.metric(label, value)


def render_empty_layout():
    render_statistics()
    with st.container(border=True, key="card_preview"):
        st.subheader("معاينة البيانات", icon=":material/table_chart:")
        st.caption("ستظهر الإعلانات المنظّفة هنا عند جاهزيتها.")
    with st.container(key="chart_grid"):
        for titles in (
            ("توزيع أسعار العرض", "عدد الإعلانات حسب الشركة المصنّعة"),
            ("سنة الصنع مقابل سعر العرض", "أسعار العرض حسب نوع الوقود"),
        ):
            columns = st.columns(2)
            for column, title in zip(columns, titles):
                with column.container(border=True):
                    st.subheader(title)
                    st.caption("تُضاف الرسوم عند توفر البيانات.")


def chart(frame, x, y, kind, x_label, y_label, description):
    st.echarts_chart(
        {
            "dataset": {"source": frame},
            "tooltip": {},
            "grid": {"containLabel": True, "left": 25, "right": 30, "bottom": 55},
            "xAxis": {
                "type": "category" if kind == "bar" else "value",
                "name": x_label, "nameLocation": "middle", "nameGap": 35,
                **({"min": "dataMin", "max": "dataMax"} if x == "سنة الصنع" else {}),
            },
            "yAxis": {"type": "value", "name": y_label},
            "series": [{"type": kind, "encode": {"x": x, "y": y}}],
        },
        alt=description,
    )


def render_charts(frame, target):
    price_label = "سعر العرض (شيكل)"
    prices = frame[target].dropna()
    with st.container(key="chart_grid"):
        top = st.columns(2)
        bottom = st.columns(2)
        with top[0].container(border=True, key="card_chart_prices"):
            st.subheader("توزيع أسعار العرض")
            st.caption("عدد الإعلانات داخل كل فئة سعرية؛ تُستبعد الأسعار المفقودة أو غير الصالحة.")
            if prices.empty:
                st.info("لا تتوفر أسعار عرض موجبة وصالحة لرسم توزيع الأسعار.")
            else:
                counts, edges = np.histogram(prices, bins=min(20, max(1, prices.nunique())))
                distribution = pd.DataFrame({
                    "الفئة السعرية (شيكل)": [
                        f"{low:,.0f} – {high:,.0f}" for low, high in zip(edges[:-1], edges[1:])
                    ],
                    "عدد الإعلانات": counts,
                })
                chart(
                    distribution, "الفئة السعرية (شيكل)", "عدد الإعلانات", "bar",
                    "الفئة السعرية (شيكل)", "عدد الإعلانات",
                    "توزيع الإعلانات ذات الأسعار الصالحة على فئات سعر العرض بالشيكل.",
                )

        with top[1].container(border=True, key="card_chart_makes"):
            st.subheader("عدد الإعلانات حسب الشركة المصنّعة")
            st.caption("يُحسب كل إعلان ذي شركة معروفة، حتى إذا كان سعره مفقودًا أو غير صالح.")
            if "make" not in frame or frame["make"].dropna().empty:
                st.info("لا تتوفر أسماء شركات مصنّعة صالحة لهذا الرسم.")
            else:
                counts = frame["make"].dropna().value_counts().rename_axis("الشركة المصنّعة")
                counts = counts.reset_index(name="عدد الإعلانات")
                chart(counts, "الشركة المصنّعة", "عدد الإعلانات", "bar",
                      "الشركة المصنّعة", "عدد الإعلانات",
                      "مقارنة عدد إعلانات السيارات لكل شركة مصنّعة في الملف المنظّف.")

        with bottom[0].container(border=True, key="card_chart_years"):
            st.subheader("سنة الصنع مقابل سعر العرض")
            st.caption("كل نقطة تمثّل إعلانًا له سعر موجب وسنة صحيحة؛ العلاقة وصفية ولا تثبت السببية.")
            pairs = frame.dropna(subset=[target, "model_year"]) if "model_year" in frame else pd.DataFrame()
            if pairs.empty:
                st.info("لا تتوفر أزواج صالحة من سنة الصنع وسعر العرض لهذا الرسم.")
            else:
                points = pairs[["model_year", target]].rename(
                    columns={"model_year": "سنة الصنع", target: price_label}
                )
                chart(points, "سنة الصنع", price_label, "scatter", "سنة الصنع", price_label,
                      "أسعار العرض بالشيكل مقابل سنة الصنع لكل إعلان ذي قيم صالحة.")

        with bottom[1].container(border=True, key="card_chart_fuels"):
            st.subheader("أسعار العرض حسب نوع الوقود")
            st.caption("يعرض الرسم وسيط سعر العرض لكل نوع وقود، مع استبعاد القيم المفقودة وغير الصالحة.")
            pairs = frame.dropna(subset=[target, "fuel_type"]) if "fuel_type" in frame else pd.DataFrame()
            if pairs.empty:
                st.info("لا تتوفر أزواج صالحة من نوع الوقود وسعر العرض لهذا الرسم.")
            else:
                median_label = "وسيط سعر العرض (شيكل)"
                medians = pairs.groupby("fuel_type")[target].median().reset_index()
                medians = medians.rename(columns={"fuel_type": "نوع الوقود", target: median_label})
                chart(medians, "نوع الوقود", median_label, "bar", "نوع الوقود", median_label,
                      "مقارنة وسيط أسعار العرض بالشيكل بين أنواع الوقود ذات الأسعار الصالحة.")


def render():
    page_header("استكشاف البيانات", "نظرة على السيارات وأسعار العرض في السوق الفلسطيني.")
    directory = paths.project_path("data", "processed")
    files = sorted(directory.rglob("*.csv")) if directory.exists() else []
    if not files:
        st.info("لا توجد بيانات منظّفة حاليًا؛ ستُضاف البيانات لاحقًا.")
        render_empty_layout()
        return
    if len(files) > 1:
        st.warning("يوجد أكثر من ملف بيانات؛ ننتظر تحديد النسخة المعتمدة للعرض.")
        render_empty_layout()
        return
    try:
        path, config = files[0], paths.project_path("config.yaml")
        frame, target, features = load_data(
            str(path), fingerprint(path), str(config), fingerprint(config)
        )
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        st.warning("تعذّر عرض البيانات؛ صيغة الملف أو الأعمدة غير متوافقة.")
        render_empty_layout()
        return
    if frame.empty:
        st.info("ملف البيانات المنظّفة موجود لكنه لا يحتوي على إعلانات.")
        render_empty_layout()
        return
    st.caption(f"المصدر: {path.relative_to(paths.REPO_ROOT).as_posix()}")
    available = [name for name in features if name in frame]
    missing = [LABELS.get(name, name) for name in features if name not in frame]
    if missing:
        st.warning("خصائص غير موجودة في الملف: " + "، ".join(missing))
    prices = frame[target].dropna()
    render_statistics(
        f"{len(frame):,}", f"{len(available)} / {len(features)}",
        f"{prices.min():,.0f} – {prices.max():,.0f}" if not prices.empty else "غير متاح",
    )
    invalid_prices = int(frame[target].isna().sum())
    st.caption(f"استُبعد {invalid_prices} سعر مفقود أو غير صالح من حساب الأسعار.")
    with st.container(border=True, key="card_preview"):
        st.subheader("معاينة البيانات", icon=":material/table_chart:")
        st.caption("أول 100 إعلان؛ تظهر القيم غير الصالحة كخانات فارغة.")
        st.dataframe(
            frame.head(100).rename(columns={**LABELS, target: "سعر العرض (شيكل)"}),
            hide_index=True, alt="معاينة أول مئة إعلان من بيانات السيارات المنظّفة ومواصفاتها وأسعار عرضها.",
        )
    render_charts(frame, target)
