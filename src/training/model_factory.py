"""Construct regressors with the shared vehicle preprocessing."""

from xgboost import XGBRegressor

from src.data.preprocessing import build_pipeline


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
