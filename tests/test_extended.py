import math

import pytest

from src.evaluation.extended import load_checked
from src.evaluation.metrics import regression_metrics


def test_currency_and_relative_errors():
    m = regression_metrics([100, 200, 300, 0], [90, 240, 210, 0])
    assert m["rows"] == 4 and m["percentage_error_rows"] == 3
    assert m["mae_ils"] == 35
    assert m["rmse_ils"] == pytest.approx(math.sqrt(2450))
    assert m["r2"] == pytest.approx(1 - 9800 / 50000)
    assert m["median_ae_ils"] == 25
    assert m["p90_ae_ils"] == pytest.approx(75)
    assert m["p95_ae_ils"] == pytest.approx(82.5)
    assert m["mape_percent"] == 20
    for i in (1, 2, 3):
        assert m[f"within_{10*i}_percent"] == pytest.approx(100*i/3)


def test_undefined_and_perfect():
    m = regression_metrics([0, 0], [10, -10])
    assert m["mae_ils"] == 10 and m["r2"] is None
    assert all(v is None for k, v in m.items() if k.endswith("_percent"))
    assert regression_metrics([10], [10])["r2"] is None
    assert regression_metrics([10, 20], [10, 20])["r2"] == 1
    assert regression_metrics([100], [131])["within_30_percent"] == 0


@pytest.mark.parametrize("actual,predicted", [
    ([], []), ([1], [1, 2]), ([[1]], [[1]]), ([math.inf], [1]), ([1], [math.nan]),
])
def test_invalid_inputs(actual, predicted):
    with pytest.raises(ValueError):
        regression_metrics(actual, predicted)


def test_reject_changed_binary_before_loading(tmp_path):
    path = tmp_path / "tuned_svr.joblib"
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="fingerprint"):
        load_checked(path, {}, [], "asking_price_ils")
