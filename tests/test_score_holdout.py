from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation import score_holdout


@pytest.mark.parametrize("review_available", [True, False])
def test_score_reports_original_and_reviewed_cohorts(
    tmp_path, monkeypatch, capsys, review_available,
):
    count = 1748
    test = pd.DataFrame({
        "dataset_source": "Cars4Sale.ps",
        "source_row": range(3253, 3253 + count),
        "model_year": 2015,
        "asking_price_ils": [27480] + [10000] * (count - 1),
    })
    monkeypatch.setattr(score_holdout, "load_holdout_split", lambda root: (None, test))
    monkeypatch.setattr(score_holdout.joblib, "load", lambda path: SimpleNamespace(
        predict=lambda features: np.full(len(features), 10000),
    ))
    if review_available:
        review_path = tmp_path / score_holdout.REVIEW_PATH
        review_path.parent.mkdir(parents=True)
        review_path.write_text(
            "dataset_source,source_row,status\n"
            "Cars4Sale.ps,3253,excluded_from_final_evaluation\n"
            "Cars4Sale.ps,3254,pending\n",
            encoding="utf-8",
        )

    config = {"data": {"features": ["model_year"], "target": "asking_price_ils"}}
    score_holdout.score_reported_holdout(tmp_path, config)
    output = capsys.readouterr().out

    assert "Original test (n=1,748)" in output
    if review_available:
        assert "After review (n=1,747)" in output
        assert output.count("| 10.00 | 0.00 |") == 3
    else:
        assert output.count("| 10.00 | Unavailable |") == 3
        assert "listing_review_flags.csv is missing" in output


def test_single_pipeline(monkeypatch):
    monkeypatch.setattr("sys.argv", ["score_holdout", "--model", "owner.joblib"])
    calls = []
    monkeypatch.setattr(score_holdout, "score_reported_holdout",
                        lambda root, config, models: calls.append(models))
    score_holdout.main()
    assert calls == [[("owner", "owner.joblib")]]


def test_rejects_shared_vehicle_group(tmp_path):
    folder = tmp_path / "data/processed"
    folder.mkdir(parents=True)
    pd.DataFrame({"vehicle_group": ["a", "a"], "split": ["train", "test"]}).to_csv(
        folder / "palestine_cars_70_30.csv", index=False,
    )
    with pytest.raises(ValueError, match="both sides"):
        score_holdout.load_holdout_split(tmp_path)
