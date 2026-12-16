"""Published aggregate results from the team's grouped model evaluation."""

import streamlit as st

from styles import page_header


def render():
    page_header("Models & Results", "Compare model performance when estimating used-car asking prices.")
    st.subheader("Model error comparison")
    st.write(
        "Values show mean absolute error in ILS (MAE). Lower error means more accurate estimates. "
        "SVR had the lowest original-holdout MAE among the five regressors."
    )
    rows = [
        ("Training-median baseline", "31,862.48", "35,646.02", "35,635.26"),
        ("Random Forest", "11,734.15", "13,674.02", "13,601.89"),
        ("SVR", "10,286.46", "12,020.06", "11,947.68"),
        ("XGBoost", "11,393.33", "12,968.66", "12,899.38"),
        ("Linear Regression", "13,557.13", "16,738.01", "16,665.29"),
        ("Decision Tree", "14,260.36", "15,807.02", "15,744.26"),
    ]
    columns = ["Model", "Cross-validation", "Original holdout", "Reviewed holdout"]
    st.table([dict(zip(columns, row)) for row in rows],
             alt="Model MAE in ILS, separating cross-validation, original holdout and reviewed holdout results.")
    st.caption(
        "The primary evaluation includes 1,748 listings. The last column shows the effect of excluding one installment advertisement "
        "whose cash asking price could not be verified after reviewing errors, leaving 1,747 listings."
    )
    st.subheader("Training and evaluation method")
    st.write(
        "Models use manufacturer, model, model year and fuel type. "
        "We divided 4,080 training listings into five folds with seed 42, keeping listings "
        "with the same recorded vehicle-group ID together. The table shows mean error across the five folds."
    )
    st.write(
        "The same folds were used to select Random Forest, SVR and XGBoost settings, so "
        "validation results may be optimistic."
    )
    with st.expander("Model settings"):
        st.markdown("**Baseline** predicts the median asking price of the training partition.")
        st.markdown(
            "**Random Forest**: 12 configurations, 100 trees and seed 42. "
            "Selected settings: `max_features=0.5` and `min_samples_leaf=1`, `max_depth=None`."
        )
        st.markdown(
            "**SVR**: 18 configurations with an RBF kernel and standardized training prices. "
            "Selected settings: `C=16` and `epsilon=0.1`, `gamma=0.08`."
        )
        st.markdown("**XGBoost**: 25 configurations. Selected settings include `n_estimators=500`, `max_depth=7` and `learning_rate=0.1`.")
