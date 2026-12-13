"""Construct models with the shared vehicle preprocessing."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.data.preprocessing import build_pipeline


def build_svr_pipeline():
    """Fit SVR on standardized prices and return predictions in ILS.

    Both feature preprocessing and target scaling are fitted on training rows
    only when the complete pipeline is cloned by the shared evaluator.
    These fixed starting settings are not tuned on the example listings.
    """
    regressor = TransformedTargetRegressor(
        regressor=SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"),
        transformer=StandardScaler(),
    )
    return build_pipeline(regressor)


def build_xgboost_pipeline(random_state):
    """Use fixed baseline settings and predict asking prices directly in ILS."""
    regressor = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=100,
        n_jobs=1,
        random_state=random_state,
    )
    return build_pipeline(regressor)
