"""Read explicitly supplied cleaned data; never fall back to raw/synthetic data."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yaml


def load_cleaned_csv(path: Path, target: str, features: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if target not in frame:
        raise ValueError(f"عمود سعر العرض المطلوب غير موجود: {target}.")
    columns = [column for column in [*features, target] if column in frame]
    return frame.loc[:, columns].copy()


def prepare_exploration_data(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Sanitize a display copy without rewriting or imputing source observations."""
    frame = frame.copy()
    prices = pd.to_numeric(frame[target], errors="coerce")
    frame[target] = prices.where(np.isfinite(prices) & (prices > 0))
    if "model_year" in frame:
        years = pd.to_numeric(frame["model_year"], errors="coerce")
        current_year = datetime.now(ZoneInfo("Asia/Hebron")).year
        # Historical cars remain valid; reject fractions and impossible years.
        valid = np.isfinite(years) & years.between(1886, current_year + 1)
        frame["model_year"] = years.where(valid & (years % 1 == 0))
    for column in ("make", "model", "fuel_type"):
        if column in frame:
            frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    return frame


def fingerprint(path: Path) -> tuple[int, int]:
    """Version a real file for the cache without reading or modifying its contents."""
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


@st.cache_data(max_entries=4, show_spinner=False)
def load_data(
    path: str,
    data_version: tuple[int, int],
    config_path: str,
    config_version: tuple[int, int],
) -> tuple[pd.DataFrame, str, list[str]]:
    """Read the configured cleaned CSV; file versions keep cached data current."""
    # Both versions are cache keys: modifying either file invalidates its entry.
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    schema = config["data"]
    target, features = schema["target"], schema["features"]
    if not isinstance(target, str) or not isinstance(features, list):
        raise ValueError("مخطط الأعمدة في ملف إعدادات المشروع غير صالح.")
    if not features or not all(isinstance(name, str) for name in features):
        raise ValueError("قائمة خصائص التوقّع في ملف الإعدادات غير صالحة.")
    frame = load_cleaned_csv(Path(path), target, features)
    return prepare_exploration_data(frame, target), target, features
