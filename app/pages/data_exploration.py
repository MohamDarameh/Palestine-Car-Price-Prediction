import numpy as np
import pandas as pd
import streamlit as st

from paths import project_path
from styles import page_header


FEATURES = {
    "make": "Manufacturer",
    "model": "Model",
    "model_year": "Model year",
    "fuel_type": "Fuel type",
}
PRICE = "asking_price_ils"


def render():
    page_header("Data Exploration", "Asking-price and vehicle statistics from the training dataset.")
    path = project_path("data", "processed", "palestine_cars_70_30.csv")
    if not path.is_file():
        st.info("To view statistics, provide the approved local split file at data/processed/palestine_cars_70_30.csv.")
        return
    try:
        cars = pd.read_csv(path, usecols=[*FEATURES, PRICE, "split"])
    except (OSError, ValueError):
        st.error("Unable to read the dataset. Check the CSV format and required columns.")
        return

    train = cars.loc[cars["split"].eq("train")].copy()
    if train.empty:
        st.warning("The split file contains no training listings.")
        return
    parsed = pd.to_numeric(train[PRICE], errors="coerce")
    train[PRICE] = parsed.where(np.isfinite(parsed) & parsed.gt(0))
    prices = train[PRICE].dropna()

    listings, average, median = st.columns(3)
    listings.metric("Training listings", f"{len(train):,}")
    average.metric("Mean asking price (ILS)", f"{prices.mean():,.0f}" if not prices.empty else "Unavailable")
    median.metric("Median asking price (ILS)", f"{prices.median():,.0f}" if not prices.empty else "Unavailable")
    st.caption("Sources: team data and Cars4Sale.ps. Values are advertised asking prices in ILS.")
    summary = train[[*FEATURES, PRICE]].isna().sum().rename(index={**FEATURES, PRICE: "Asking price"})
    with st.expander("Features and missing values"):
        st.table(summary.rename("Missing or invalid values").to_frame(), alt="Missing or invalid values in training features and asking prices.")

    if prices.empty:
        st.warning("No valid prices are available to display the price distribution.")
    else:
        st.subheader("Asking-price distribution")
        counts, edges = np.histogram(prices, bins=12)
        ranges = [f"{low:,.2f} – {high:,.2f}" for low, high in zip(edges[:-1], edges[1:])]
        histogram = pd.DataFrame({"Price range (ILS)": ranges, "Listing count": counts})
        st.bar_chart(histogram, x="Price range (ILS)", y="Listing count", sort=False,
                     alt="Distribution of advertised asking prices in the training data.")

    st.subheader("Listings by fuel type")
    fuels = train["fuel_type"].value_counts()
    if fuels.empty:
        st.info("Fuel type is unavailable in the training data.")
    else:
        st.bar_chart(fuels.rename("Listing count").rename_axis("Fuel type"), sort=False,
                     alt="Number of training listings by fuel type.")

    st.subheader("Median asking price by model year")
    train["model_year"] = pd.to_numeric(train["model_year"], errors="coerce")
    by_year = train.groupby("model_year")[PRICE].agg(["count", "median"])
    by_year = by_year.loc[by_year["count"].ge(20)]
    if by_year.empty:
        st.info("No model year has at least 20 valid asking prices.")
    else:
        st.line_chart(by_year["median"].rename("Median asking price (ILS)").rename_axis("Model year"),
                      alt="Median asking price by model year for years with at least 20 valid prices.")
        st.caption("Only model years with at least 20 valid asking prices are shown.")
