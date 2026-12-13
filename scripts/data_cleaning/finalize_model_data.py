"""Prepare one private model CSV and optionally compare old-only versus merged data."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from statistics import median
from pathlib import Path

import merge_local as merge

OLD = "previous_local"
NEW = "Cars4Sale.ps"
PRICE = "asking_price_ils"
FEATURES = list(merge.CORE[:-1])
MONTH_START = "2025-12"
MONTH_CUT = "2026-10"
MONTH_END = "2026-11"


def month_period(month):
    if MONTH_START <= month < MONTH_CUT:
        return "train"
    if MONTH_CUT <= month <= MONTH_END:
        return "test"
    return "outside"

STANDARD = merge.CORE + ("split", "vehicle_group", "dataset_source", "source_row", "listing_date", "published_month", "price_quality")
POSITIVE = {"1", "1 0", "true", "yes", "y", "نعم", "inferred", "estimated", "corrected", "استدلالي", "استدلاليه", "تم التصحيح"}
NEGATIVE = {"0", "0 0", "false", "no", "n", "لا", "original", "unchanged", "غير معدل", "غير مصحح"}
OBSERVED = {"raw", "observed", "reported", "original", "unchanged", "reported price", "seller reported", "as listed",
            "listed", "asking price", "advertised", "اصلي", "معلن", "مذكور", "السعر المعلن"}
PENDING = {"pending", "hold", "unresolved", "needs review", "suspicious", "معلق", "غير مؤكد", "يحتاج مراجعته"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def row_id(row):
    return (row["dataset_source"], int(row["source_row"]))


def qualify_price(row, blank_flag_is_original, has_flag_field, inferred_rows):
    if row["dataset_source"] == OLD:
        return "prior_local"
    flag = merge.key(row["source_price_inferred"])
    status = merge.key(row["source_price_status"])
    if int(row["source_row"]) in inferred_rows:
        return "inferred_price"
    if any(status == name or status.startswith(name + " ") for name in PENDING):
        return "pending_price"
    if flag in POSITIVE or any(status == name or status.startswith(name + " ") for name in POSITIVE):
        return "inferred_price"
    if flag in NEGATIVE or status in OBSERVED or (has_flag_field and not flag and not status and blank_flag_is_original):
        return "observed_asking_price"
    return "release_asking_price_unflagged"


class Groups:
    def __init__(self):
        self.links = {}

    def root(self, value):
        path = []
        while value in self.links:
            path.append(value)
            value = self.links[value]
        for node in path:
            self.links[node] = value
        return value

    def connect(self, left, right):
        a, b = self.root(left), self.root(right)
        if a != b:
            self.links[b] = a


def vehicle_groups(rows, exact_matches, close_matches):
    groups = Groups()
    known = {}
    same_inputs = {}
    price_groups = defaultdict(list)
    duplicate_ids = {row_id(row) for row in exact_matches}
    for row in rows + exact_matches:
        ident = row_id(row)
        old_group = row["previous_vehicle_group_id"]
        if old_group:
            groups.connect(known.setdefault(old_group, ident), ident)
        km = row["audit_mileage_km"]
        if km:
            predictors = (*merge.spec(row), km)
            groups.connect(same_inputs.setdefault(predictors, ident), ident)
        price_groups[(*merge.spec(row), row[PRICE])].append((ident, bool(km)))
        if ident in duplicate_ids:
            groups.connect(ident, (row["kept_source"], int(row["kept_row"])))
    # A common price and four equal inputs alone do not prove a duplicate.
    # If mileage is unavailable, use that combination only as a conservative split group.
    for members in price_groups.values():
        if any(not has_km for _, has_km in members):
            for ident, _ in members[1:]:
                groups.connect(members[0][0], ident)
    for pair in close_matches:
        groups.connect((OLD, int(pair["previous_row"])), (NEW, int(pair["licensed_row"])))
    # Flag likely cross-period relists using only exported vehicle attributes.
    buckets = defaultdict(lambda: [[], []])
    for r in rows + exact_matches:
        km = int(r["audit_mileage_km"] or 0)
        period = month_period(r["published_month"])
        if r["dataset_source"] == NEW and km > 0 and period != "outside":
            buckets[merge.spec(r)][period == "test"].append((km, Decimal(r[PRICE]), row_id(r)))
    for early, late in buckets.values():
        late.sort()
        for km, price, rid in early:
            for km2, price2, rid2 in late:
                if km2 > km + 2000:
                    break
                if km2 >= km - 2000 and max(price, price2) <= min(price, price2) * Decimal("1.05"):
                    groups.connect(rid, rid2)
    return {row_id(row): groups.root(row_id(row)) for row in rows + exact_matches}


def select_test(rows, exact, groups, qualities):
    old = [r for r in rows + exact if r["dataset_source"] == OLD]
    old_groups = {groups[row_id(r)] for r in old}
    old_test_groups = {groups[row_id(r)] for r in old if r["previous_course_split"] == "test"}
    old_test = {row_id(r) for r in rows if r["dataset_source"] == OLD and r["previous_course_split"] == "test"}
    late = {row_id(r) for r in rows if r["dataset_source"] == NEW and
            month_period(r["published_month"]) == "test" and qualities[row_id(r)] != "pending_price"}
    new_test = {rid for rid in late if groups[rid] not in old_groups}
    return old_test_groups | {groups[rid] for rid in new_test}, old_test | new_test, {
        "cars4sale_late_rows_before_group_filter": len(late),
        "cars4sale_late_rows_held_out": len(new_test),
        "cars4sale_late_rows_excluded_due_to_old_overlap": len(late - new_test),
        "old_test_rows_retained": len(old_test),
    }


def prepare(directory, blank_flag_is_original, inferred_row_file, benchmark):
    rows = read(directory / "palestine_cars_working.csv")
    exact_matches = read(directory / "review_exact_matches.csv")
    close_matches = read(directory / "review_possible_relists.csv")
    merge_result = json.loads((directory / "merge_summary.json").read_text(encoding="utf-8"))
    has_flag_field = "price_inferred" in merge_result.get("cars4sale_price_quality_columns", {})
    inferred_rows = set()
    if inferred_row_file:
        inferred_rows = {int(r["source_row"]) for r in read(inferred_row_file)}
    assert rows and len({row_id(row) for row in rows}) == len(rows)
    groups = vehicle_groups(rows, exact_matches, close_matches)
    group_labels = {g: f"g{i + 1:05d}" for i, g in enumerate(sorted(set(groups.values())))}
    qualities = {row_id(row): qualify_price(row, blank_flag_is_original, has_flag_field, inferred_rows) for row in rows}
    holdout_groups, holdout_rows, split_stats = select_test(rows, exact_matches, groups, qualities)

    final, deferred = [], []
    for row in rows:
        rid = row_id(row)
        group, quality = groups[rid], qualities[rid]
        why = ""
        period = month_period(row["published_month"])
        if quality == "pending_price":
            why = quality
        elif row["dataset_source"] == NEW and period == "outside":
            why = "missing_or_out_of_release_month"
        elif row["dataset_source"] == NEW and period == "test" and rid not in holdout_rows:
            why = "late_row_overlaps_previous_local_data"
        elif group in holdout_groups and rid not in holdout_rows:
            why = "same_vehicle_group_as_held_out_row"
        fields = {k: row[k] for k in merge.CORE + ("dataset_source", "source_row", "listing_date", "published_month")}
        fields.update(vehicle_group=group_labels[group], price_quality=quality)
        if why:
            deferred.append(dict(fields, split="excluded", reason=why))
        else:
            final.append(dict(fields, split="test" if rid in holdout_rows else "train"))

    train_group = {r["vehicle_group"] for r in final if r["split"] == "train"}
    test_group = {r["vehicle_group"] for r in final if r["split"] == "test"}
    assert not (train_group & test_group)
    archived = {row_id(r) for r in rows if r["dataset_source"] == OLD and r["previous_course_split"] == "test"}
    assert all(r["split"] == month_period(r["published_month"]) for r in final if r["dataset_source"] == NEW)
    assert all(row_id(r) in archived for r in final if r["split"] == "test" and r["dataset_source"] == OLD)
    assert len(final) + len(deferred) == len(rows)
    merge.write_csv(directory / "palestine_cars_model.csv", final, STANDARD)
    merge.write_csv(directory / "review_model_exclusions.csv", deferred, STANDARD + ("reason",))
    counts = {part: dict(Counter(r["dataset_source"] for r in final if r["split"] == part)) for part in ("train", "test")}
    both = all(counts[part].get(source, 0) for source in (OLD, NEW) for part in ("train", "test"))
    price_summary = {}
    for part in ("train", "test"):
        price_summary[part] = {}
        for source in (OLD, NEW):
            prices = [float(r[PRICE]) for r in final if r["split"] == part and r["dataset_source"] == source]
            if prices:
                price_summary[part][source] = {"min": min(prices), "median": median(prices), "max": max(prices)}
    audit_has_km = {row_id(r): bool(r["audit_mileage_km"]) for r in rows}
    report = {
        "counts_by_split_and_source": counts,
        "both_sources_present_in_train_and_test": both,
        "model_features": FEATURES,
        "asking_price_ils_descriptive_by_split_and_source": price_summary,
        "train_test_group_overlap": len(train_group & test_group),
        "cars4sale_rows_without_usable_odometer_by_split": {
            part: sum(r["dataset_source"] == NEW and r["split"] == part and not audit_has_km[row_id(r)] for r in final)
            for part in ("train", "test")
        },
        "test_policy": "Archived local test plus Cars4Sale Oct-Nov 2026 rows with no detected overlap with previous local data",
        "cars4sale_train_months": [MONTH_START, "2026-09"],
        "cars4sale_test_months": [MONTH_CUT, MONTH_END],
        "cars4sale_counts_by_split_and_month": {
            part: dict(sorted(Counter(r["published_month"] for r in final if r["split"] == part and r["dataset_source"] == NEW).items()))
            for part in ("train", "test")
        },
        "price_target": "Snapshot normalized asking prices as released, including inferential corrections; never represented as sales or original prices",
        "release_correction_count": 31,
        "release_corrections_retained_in_model_split": "unknown without row flags",
        "previous_local_holdout_used_before": True,
        "cars4sale_holdout_is_by_listing_month_only": True,
        "combined_split_is_not_a_time_forecast": True,
        "test_group_count": len(test_group),
        "rows_held_for_model_review": dict(Counter(r["reason"] for r in deferred)),
        "price_quality_counts": dict(Counter(qualities.values())),
        "blank_inferred_flag_means_original_confirmed_by_user": blank_flag_is_original and has_flag_field,
        **split_stats,
    }
    if benchmark:
        report["baseline_comparison"] = compare(final)
    (directory / "model_data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not both:
        print("WARNING: A source is missing from train or test. Check the month coverage and review report before using this split.")


def select_training_source(frame, mode):
    source = {"old_only": OLD, "cars4sale_only": NEW}.get(mode)
    return frame[frame.dataset_source.eq(source)] if source else frame


def compare(rows):
    try:
        import numpy as np
        import pandas as pd
        from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_absolute_error, median_absolute_error
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.svm import SVR
    except ImportError:
        return {"status": "Skipped: install pandas, numpy and scikit-learn to run the comparison."}

    df = pd.DataFrame(rows)
    train, test = df[df.split.eq("train")].copy(), df[df.split.eq("test")].copy()
    if train.vehicle_group.nunique() < 5 or any(not t.dataset_source.eq(source).any() for t in (train, test) for source in (OLD, NEW)):
        return {"status": "Skipped: both sources are required in both splits, with five training groups."}
    for table in [train, test]:
        table[["model_year", PRICE]] = table[["model_year", PRICE]].apply(pd.to_numeric)
        table["model"] = table["make"] + " / " + table["model"]

    def estimator(name):
        model = {
            "ridge": Ridge(alpha=1.0),
            "svr": SVR(C=12.0, epsilon=.08, gamma=.04),
        }[name]
        transform = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore"), ["make", "model", "fuel_type"]),
            ("numeric", StandardScaler(), ["model_year"]),
        ])
        return TransformedTargetRegressor(regressor=make_pipeline(transform, model), func=np.log, inverse_func=np.exp)

    cv = list(GroupKFold(n_splits=5).split(train, groups=train.vehicle_group))
    summary = {}
    for mode in ["old_only", "cars4sale_only", "merged"]:
        scores = {}
        for model in ["ridge", "svr"]:
            errors = []
            for fit_index, val_index in cv:
                fit, val = train.iloc[fit_index], train.iloc[val_index]
                fit = select_training_source(fit, mode)
                if not val.empty and not fit.empty:
                    pred = estimator(model).fit(fit[FEATURES], fit[PRICE]).predict(val[FEATURES])
                    errors.extend(abs(pred - val[PRICE].to_numpy()))
            if errors:
                scores[model] = float(np.mean(errors))
        if not scores:
            return {"status": "Skipped: not enough eligible data in validation folds."}
        summary[mode] = {"cv_mae_ils": scores, "selected_by_cv": min(scores, key=scores.get)}

    def metrics(y, pred):
        return {"rows": len(y), "mae_ils": float(mean_absolute_error(y, pred)),
                "median_absolute_error_ils": float(median_absolute_error(y, pred)),
                "within_20_percent": float(100 * np.mean(abs(pred - y) / y <= .2))}

    for mode, entry in summary.items():
        fit = select_training_source(train, mode)
        pred = estimator(entry["selected_by_cv"]).fit(fit[FEATURES], fit[PRICE]).predict(test[FEATURES])
        y = test[PRICE].to_numpy()
        entry["test"] = metrics(y, pred)
        entry["test_by_source"] = {}
        for source in (OLD, NEW):
            mask = test.dataset_source.eq(source).to_numpy()
            entry["test_by_source"][source] = metrics(y[mask], pred[mask])
    return {"status": "complete", "primary_training_variant": "merged", "variants": summary}



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--blank-price-flag-is-original", action="store_true",
                        help="Use only if the provider confirms blanks in its correction column mean observed asking prices.")
    parser.add_argument("--inferred-source-rows", type=Path,
                        help="Optional CSV with source_row listing verified inferred prices for labeling (not exclusion).")
    parser.add_argument("--benchmark", action="store_true")
    arguments = parser.parse_args()
    prepare(arguments.directory, arguments.blank_price_flag_is_original, arguments.inferred_source_rows, arguments.benchmark)
