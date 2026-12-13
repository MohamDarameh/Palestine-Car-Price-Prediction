from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.training.train import load_local_split, train_local


@pytest.fixture
def split(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cars = pd.read_csv(root / "examples/smoke_test_cars.csv")
    cars["vehicle_group"] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    cars["split"] = ["train"] * 8 + ["test"] * 2
    path = tmp_path / "data/processed/palestine_cars_70_30.csv"
    path.parent.mkdir(parents=True)
    cars.to_csv(path, index=False)
    return config, cars, path


def test_training_ignores_review_flags_and_holdout_prices(tmp_path, split, capsys):
    config, cars, path = split
    flags = tmp_path / "data/reference/listing_review_flags.csv"
    flags.parent.mkdir()
    flags.write_text("invalid review file", encoding="utf-8")
    cars.loc[cars.split == "test", "asking_price_ils"] = float("nan")
    cars.to_csv(path, index=False)
    X, y, folds = load_local_split(tmp_path, config)
    assert list(X.index) == list(y.index) == list(range(8))
    assert len(folds) == 5
    groups = cars.loc[X.index, "vehicle_group"]
    for train, validation in folds:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[validation])
    train_local(tmp_path, config)
    output = capsys.readouterr().out.lower()
    assert "grouped cv" in output
    assert "test" not in output


def test_rejects_group_crossing_holdout(tmp_path, split):
    config, cars, path = split
    cars.loc[9, "vehicle_group"] = 0
    cars.to_csv(path, index=False)
    with pytest.raises(ValueError, match="both sides"):
        load_local_split(tmp_path, config)
