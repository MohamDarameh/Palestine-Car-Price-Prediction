"""Vehicle choices and evidence from the frozen training partition."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import pandas as pd

from src.data.data_loader import DATA_PATH, SPLIT_PATH, EXCLUSIONS_PATH, load_manifest_training
from src.data.preprocessing import normalize_model_names
from src.deployment_assets import BUNDLE, CATALOG, bundle_path, catalog_counts, load_reference

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["make", "model", "model_year", "fuel_type"]
LIMITED_BELOW = 5
MAKE_LABELS = {
    "Toyota": "تويوتا",
    "Hyundai": "هيونداي",
    "Volkswagen": "فولكس فاجن",
}
FUEL_LABELS = {
    "Petrol": "بنزين",
    "Diesel": "ديزل",
    "Hybrid": "هجين",
    "Electric": "كهرباء",
}
MIN_MODEL_YEAR = 1980
MAX_MODEL_YEAR = 2026
FUEL_LABELS["Plug_in_hybrid"] = "هجين قابل للشحن"



@dataclass(frozen=True)
class TrainingSupport:
    exact: int
    pair: int
    same_fuel: int
    nearby: int
    in_range: bool

    @property
    def seen(self):
        return self.exact > 0

    @property
    def level(self):
        if not self.in_range or not self.nearby:
            return "insufficient"
        if not self.seen or self.nearby < 4:
            return "limited"
        if self.exact >= LIMITED_BELOW and self.nearby >= 15:
            return "strong"
        return "moderate"


class VehicleCatalog:
    def __init__(self, train):
        rows = normalize_model_names(train[FEATURES])
        if rows.empty or rows.isna().any().any():
            raise ValueError("Incomplete training catalog")
        self.counts = Counter(rows.itertuples(index=False, name=None))
        self._index_counts()

    @classmethod
    def from_reference(cls, payload):
        catalog = cls.__new__(cls)
        catalog.counts = Counter(catalog_counts(payload))
        catalog._index_counts()
        return catalog

    def _index_counts(self):
        # One row per distinct configuration; never expand back into listings.
        rows = pd.DataFrame(list(self.counts), columns=FEATURES)
        self.models = {
            make: tuple(sorted(group.model.unique()))
            for make, group in rows.groupby("make")
        }
        self.years = {}
        self.fuels = {}
        for pair, group in rows.groupby(["make", "model"]):
            self.years[pair] = tuple(sorted(group.model_year.unique()))
            self.fuels[pair] = tuple(sorted(f.capitalize() for f in group.fuel_type.unique()))

    def support(self, make, model, model_year, fuel_type):
        frame, _ = self.validate(make, model, model_year, fuel_type)
        make, model, year, fuel = frame.iloc[0].tolist()
        pair = make, model
        years = self.years[pair]
        return TrainingSupport(
            exact=self.counts[make, model, year, fuel],
            pair=sum(n for key, n in self.counts.items() if key[:2] == pair),
            same_fuel=sum(self.counts[make, model, y, fuel] for y in years),
            nearby=sum(self.counts[make, model, y, fuel] for y in range(year - 2, year + 3)),
            in_range=bool(years[0] <= year <= years[-1]),
        )

    def validate(self, make, model, model_year, fuel_type):
        if not all(isinstance(v, str) and v.strip() and v.isprintable()
                   for v in (make, model, fuel_type)):
            raise ValueError("أدخل أسماء صحيحة للشركة والموديل والوقود.")
        if isinstance(model_year, bool) or not isinstance(model_year, Integral):
            raise ValueError("أدخل سنة الصنع كعدد صحيح.")
        if model_year <= 0:
            raise ValueError("سنة الصنع غير صالحة.")
        if not MIN_MODEL_YEAR <= model_year <= MAX_MODEL_YEAR:
            raise ValueError(f"نطاق التطبيق من {MIN_MODEL_YEAR} إلى {MAX_MODEL_YEAR} فقط.")
        make, model, fuel = make.strip(), model.strip(), fuel_type.strip().lower()
        frame = normalize_model_names(pd.DataFrame(
            [[make, model, int(model_year), fuel]], columns=FEATURES
        ))
        pair = make, frame.at[0, "model"]
        if pair not in self.years:
            raise ValueError("لا تتوفر بيانات تدريب لهذا الموديل مع الشركة المختارة.")
        if fuel.capitalize() not in self.fuels[pair]:
            raise ValueError("نوع الوقود غير مدعوم لهذا الموديل في بيانات التدريب.")
        years = self.years[pair]
        messages = []
        if not years[0] <= model_year <= years[-1]:
            messages.append(f"السنة خارج نطاق التدريب لهذا الموديل ({years[0]}–{years[-1]}).")
        count = self.counts[(*pair, model_year, fuel)]
        if not count:
            messages.append("لم تظهر هذه المواصفات معًا في التدريب. قد يكون التقدير أقل دقة.")
        elif count < LIMITED_BELOW:
            messages.append(f"بيانات التدريب المطابقة محدودة (عدد الإعلانات المطابقة: {count}).")
        return frame, messages


@lru_cache(maxsize=2)
def _training_catalog(root, revisions):
    train, _ = load_manifest_training(root, FEATURES, "asking_price_ils")
    return VehicleCatalog(train)


def vehicle_catalog():
    try:
        reference = bundle_path(ROOT, CATALOG)
        if reference.is_file():
            return VehicleCatalog.from_reference(load_reference(reference, "vehicle_catalog"))
        if (ROOT / BUNDLE).exists():
            raise ValueError("Incomplete deployment reference bundle")
        revisions = tuple((ROOT / path).stat().st_mtime_ns
                          for path in (DATA_PATH, SPLIT_PATH, EXCLUSIONS_PATH))
        return _training_catalog(ROOT, revisions)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("تعذّر تحميل بيانات التدريب. التنبؤ متوقف حتى تتوفر الملفات الصحيحة.") from exc
