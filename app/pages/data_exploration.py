"""Explore a cleaned CSV using the predictor/target names in config.yaml."""

import numpy as np
import pandas as pd
import streamlit as st
import yaml

import paths
from src.data.data_loader import fingerprint, load_data


LABELS = {
    "make": "الشركة المصنّعة", "model": "موديل السيارة",
    "model_year": "سنة الصنع", "fuel_type": "نوع الوقود",
    "asking_price_ils": "سعر العرض (شيكل)",
}


def render_empty_layout():
    for heading, description in (
        ("إحصاءات البيانات", "ستظهر أعداد الإعلانات والخصائص ونطاق الأسعار عند جاهزية البيانات."),
        ("معاينة البيانات", "سيُعرض جدول الإعلانات المنظّفة هنا."),
        ("الرسوم البيانية", "ستظهر توزيعات الأسعار وعلاقتها بمواصفات السيارات هنا."),
    ):
        with st.container(border=True):
            st.subheader(heading)
            st.caption(description)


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
    st.title("استكشاف البيانات")
    st.markdown("ملخص وصفي لبيانات الإعلانات المنظّفة؛ الأسعار هي أسعار العرض بالشيكل.")
    directory = paths.project_path("data", "processed")
    files = sorted(directory.rglob("*.csv")) if directory.exists() else []
    if not files:
        st.info("لا توجد بيانات منظّفة حاليًا؛ ستُضاف البيانات لاحقًا.")
        render_empty_layout()
        return
    if len(files) > 1:
        st.warning(
            "يوجد أكثر من ملف CSV منظّف. يلزم تحديد ملف الإعلانات المعتمد قبل عرضه؛ "
            "لن تُدمج الملفات أو تُختَر إحداها تلقائيًا."
        )
        return
    try:
        path, config = files[0], paths.project_path("config.yaml")
        frame, target, features = load_data(
            str(path), fingerprint(path), str(config), fingerprint(config)
        )
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        st.warning("تعذّر تحميل البيانات المنظّفة؛ تحقّق من صيغة CSV ومخطط الأعمدة.")
        st.caption("أسماء الأعمدة المتوقعة موثقة في config.yaml؛ عمود سعر العرض إلزامي.")
        return
    if frame.empty:
        st.info("ملف البيانات المنظّفة موجود لكنه لا يحتوي على إعلانات.")
        return
    st.caption(f"المصدر: {path.relative_to(paths.REPO_ROOT).as_posix()}")
    available = [name for name in features if name in frame]
    missing = [LABELS.get(name, name) for name in features if name not in frame]
    if missing:
        st.warning("خصائص غير موجودة في الملف: " + "، ".join(missing))
    prices = frame[target].dropna()
    columns = st.columns(3)
    columns[2].metric("عدد الإعلانات", f"{len(frame):,}")
    columns[1].metric("خصائص التوقّع المتوفرة", f"{len(available)} / {len(features)}")
    columns[0].metric(
        "نطاق أسعار العرض (شيكل)",
        f"{prices.min():,.0f} – {prices.max():,.0f}" if not prices.empty else "غير متاح",
    )
    invalid_prices = int(frame[target].isna().sum())
    st.caption(
        f"أسعار مفقودة أو غير صالحة: {invalid_prices} من {len(frame)} إعلانًا. "
        "تظل الإعلانات ضمن العدد الكلي، وتُستبعد قيمها غير الصالحة من الإحصاءات والرسوم فقط."
    )
    st.caption(
        "لا تُعوّض القيم المفقودة. تُستبعد السنوات الكسرية وغير الواقعية "
        "(قبل 1886 أو بعد السنة الحالية التالية) من رسم سنة الصنع فقط."
    )
    st.subheader("معاينة البيانات")
    st.caption("أول 100 إعلان؛ تظهر القيم المفقودة أو غير الصالحة كخانات فارغة.")
    st.dataframe(
        frame.head(100).rename(columns={**LABELS, target: "سعر العرض (شيكل)"}),
        hide_index=True, alt="معاينة أول مئة إعلان من بيانات السيارات المنظّفة ومواصفاتها وأسعار عرضها.",
    )
    render_charts(frame, target)
