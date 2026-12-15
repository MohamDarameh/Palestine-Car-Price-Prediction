import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted):
    """Currency errors and relative errors, excluding nonpositive APE denominators."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected nonempty matching one-dimensional prices.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Prices and predictions must be finite.")
    positive = actual > 0
    ape = np.abs(predicted[positive] - actual[positive]) / actual[positive] * 100
    errors = np.abs(actual - predicted)
    return {
        "rows": len(actual),
        "mae_ils": float(mean_absolute_error(actual, predicted)),
        "rmse_ils": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) > 0 else None,
        "percentage_error_rows": int(positive.sum()),
        "mape_percent": float(ape.mean()) if len(ape) else None,
        "median_ape_percent": float(np.median(ape)) if len(ape) else None,
        "median_ae_ils": float(np.median(errors)),
        "p90_ae_ils": float(np.percentile(errors, 90)),
        "p95_ae_ils": float(np.percentile(errors, 95)),
        "within_30_percent": float((ape <= 30).mean() * 100) if len(ape) else None,
        "within_10_percent": float((ape <= 10).mean() * 100) if len(ape) else None,
        "within_20_percent": float((ape <= 20).mean() * 100) if len(ape) else None,
    }
