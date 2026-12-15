import pandas as pd
import pytest

from src.evaluation.error_analysis import aggregate, segments


def test_training_counts_aliases_and_boundaries():
    test = pd.DataFrame(dict(make=["Toyota"] * 5, model=["landcruiser"] * 2 + ["Other"] * 3,
                             model_year=[2019, 2020, 2024, 2025, 2025], fuel_type="petrol",
                             asking_price_ils=[49999, 50000, 100000, 200000, 200001],
                             dataset_source="source"))
    train = test.iloc[:1].assign(model="Land Cruiser")
    groups = segments(train, test)
    assert groups.coverage.tolist() == ["exact", "known pair only"] + ["unseen pair"] * 3
    assert groups.exact_count.tolist() == ["1-2"] + ["0"] * 4
    assert groups.pair_count.tolist() == ["1-2"] * 2 + ["0"] * 3
    assert groups.price.tolist() == ["<50k", "50-<100k", "100-<150k", "150-200k", ">200k"]
    assert groups.year.tolist() == ["2015-19", "2020-24", "2020-24", "2025+", "2025+"]


def test_signed_error_percentage_denominator_and_suppression():
    actual = pd.Series([0, 100, 100, 100, 100, 100])
    groups = pd.DataFrame({"coverage": ["a"] * 5 + ["b"]})
    result = aggregate(groups, actual, {"svr": (actual - 20).sort_index(ascending=False)})
    assert result.rows.sum() == 6
    assert result.iloc[0].bias_ils == -20
    assert result.iloc[0].percentage_error_rows == 4
    assert result.iloc[0].within_20_percent == 100
    assert result.iloc[0].reliability == "small"
    assert pd.isna(result.iloc[1].mae_ils)
