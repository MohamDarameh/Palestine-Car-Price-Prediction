import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation.diagnostics import ROOT, SVR, render


def test_report(tmp_path):
    groups = pd.read_csv(ROOT / "reports/error_analysis/groups.csv")
    scores = pd.read_csv(ROOT / "reports/extended-evaluation.csv")
    scores = scores[scores.cohort == "Primary"].set_index("model")
    scores["cv"] = scores.mae_ils
    y = np.linspace(1000, 400000, 1748)
    render(tmp_path, y, y[::-1], groups[groups.predictor == SVR], scores, dpi=60)
    files = sorted(tmp_path.glob("*.png"))
    assert [p.name[:2] for p in files] == [f"{i:02}" for i in range(1, 11)]
    for path in files:
        with Image.open(path) as image:
            assert image.size == (600, 360)
            assert image.convert("L").getextrema()[0] < 100


def test_invalid_price(tmp_path):
    with pytest.raises(ValueError, match="Nonfinite"):
        render(tmp_path, np.array([np.nan]), np.array([1]), None, None)
