"""Audit frozen car prices and compare the same models with reviewed training data."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from importlib.metadata import version
from math import log
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from src.data.data_loader import GROUP, LISTING_KEYS as KEYS, load_manifest_training
from src.data.preprocessing import normalize_model_names
from src.evaluation.score_holdout import REPORTED_EXCLUSIONS, REPORTED_TEST_COUNT
PRICE = "asking_price_ils"
SPEC = ["make", "model", "fuel_type"]
MILEAGE = "audit_mileage_km"
QUARANTINED = {"documented_invalid", "placeholder_price", "severe_price_outlier"}


def read_sources(old_path, licensed):
    old_columns = [PRICE, "mileage_km"]
    if old_path.suffix.casefold() == ".zip":
        with ZipFile(old_path) as archive:
            matches = [name for name in archive.namelist()
                       if Path(name).name == "Palestine_Used_Cars_Real_Ready.csv"]
            if len(matches) != 1:
                raise ValueError("Provide the team's original CSV or a ZIP containing one copy of it.")
            with archive.open(matches[0]) as source:
                old = pd.read_csv(source, usecols=old_columns)
    else:
        old = pd.read_csv(old_path, usecols=old_columns)
    with ZipFile(licensed) as archive:
        with archive.open("cars4sale_dataset.csv") as source:
            recent = pd.read_csv(source, usecols=["price_ils", "mileage_km", "condition"])
    sources = pd.concat([
        old.assign(dataset_source="previous_local", source_row=old.index + 2),
        recent.rename(columns={"price_ils": PRICE}).assign(dataset_source="Cars4Sale.ps", source_row=recent.index + 2),
    ], ignore_index=True)
    sources["mileage_km"] = sources["mileage_km"].where(sources["mileage_km"].gt(0))
    return sources.rename(columns={PRICE: "source_price_ils", "mileage_km": MILEAGE})


def peer_prices(peers):
    prices = defaultdict(list)
    for peer in peers:
        prices[peer.vehicle_group].append(peer.asking_price_ils)
    return [median(group) for group in prices.values()]


def price_ratio(price, peers):
    return price / median(peers) if peers else None


def gap_factor(ratio):
    return max(ratio, 1 / ratio)


def sparse_reference(row, candidates, conventional):
    near = [peer for peer in candidates if peer.vehicle_group != row.vehicle_group
            and abs(peer.model_year - row.model_year) <= 4]
    prices = peer_prices(near)
    method = "same_fuel_within_four_years"
    if len(prices) < 3 or not any(abs(peer.model_year - row.model_year) <= 2 for peer in near):
        if not near or row.fuel_type not in {"diesel", "petrol"}:
            return None, {}
        other_fuel = [
            peer for peer in conventional if peer.vehicle_group != row.vehicle_group
            and peer.fuel_type != row.fuel_type and abs(peer.model_year - row.model_year) <= 2
        ]
        if len(peer_prices(other_fuel)) < 5:
            return None, {}
        prices = peer_prices(near + other_fuel)
        method = "same_model_cross_check_with_other_conventional_fuel"
    price = row.asking_price_ils
    center = median(prices)
    if price > max(prices):
        nearest_factor = price / max(prices)
    elif price < min(prices):
        nearest_factor = min(prices) / price
    else:
        nearest_factor = 1
    if abs(price - center) >= 10000 and gap_factor(price / center) >= 4 and nearest_factor >= 3:
        return "severe_price_outlier", {
            "sparse_reference_method": method, "sparse_reference_groups": len(prices),
            "sparse_reference_median_ils": center, "factor_vs_nearest_price": round(nearest_factor, 3),
        }
    return None, {}


def compare(row, candidates):
    peers = [peer for peer in candidates if peer.vehicle_group != row.vehicle_group
             and abs(peer.model_year - row.model_year) <= 2]
    windows = []
    for years, required in ((0, 5), (1, 8), (2, 8)):
        nearby = [peer for peer in peers if abs(peer.model_year - row.model_year) <= years]
        prices = peer_prices(nearby)
        windows.append((years, required, nearby, prices))
    years, required, nearby, prices = next(
        (window for window in windows if len(window[-1]) >= window[1]), windows[-1],
    )
    details = {"peer_year_window": years, "peer_groups": len(prices)}
    if len(prices) < 3:
        return "insufficient_peers", details

    price = row.asking_price_ils
    center = median(prices)
    ratio = price / center
    details.update(peer_median_ils=center, price_to_median=round(ratio, 5))
    if gap_factor(ratio) < 2.5:
        status = "no_large_price_gap" if len(prices) >= required else "limited_peers"
        return status, details

    log_prices = [log(value) for value in prices]
    log_center = median(log_prices)
    spread = median([abs(value - log_center) for value in log_prices])
    deviation = abs(log(price) - log_center) / max(1.4826 * spread, log(1.12))
    same_source = peer_prices(peer for peer in nearby if peer.dataset_source == row.dataset_source)
    similar_mileage = peer_prices(
        peer for peer in nearby
        if abs(peer.audit_mileage_km - row.audit_mileage_km) <= max(50000, row.audit_mileage_km * 0.25)
    )
    source_ratio = price_ratio(price, same_source)
    mileage_ratio = price_ratio(price, similar_mileage)
    details.update(
        robust_log_deviation=round(deviation, 3),
        same_source_groups=len(same_source), same_source_ratio=source_ratio,
        similar_mileage_groups=len(similar_mileage), similar_mileage_ratio=mileage_ratio,
    )
    contextual_match = any(
        groups >= 5 and gap_factor(context_ratio) < 2.5
        for groups, context_ratio in ((len(same_source), source_ratio), (len(similar_mileage), mileage_ratio))
    )
    details["comparable_subset_supports_price"] = contextual_match
    if (len(prices) >= required and gap_factor(ratio) >= (2.5 if years == 0 else 3.0)
            and abs(price - center) >= 5000 and deviation >= 3.5 and not contextual_match):
        return "severe_price_outlier", details
    return "price_needs_review", details


def audit_prices(rows, reference):
    groups = defaultdict(list)
    conventional = defaultdict(list)
    for name, cars in normalize_model_names(reference).groupby(SPEC):
        groups[name] = list(cars.itertuples(index=False))
        if name[-1] in {"diesel", "petrol"}:
            conventional[name[:2]].extend(groups[name])
    results = []
    for row in normalize_model_names(rows).itertuples(index=False):
        listing = (row.dataset_source, row.source_row)
        spec = (row.make, row.model, row.fuel_type)
        status, details = compare(row, groups[spec])
        if status in {"insufficient_peers", "limited_peers", "price_needs_review"}:
            sparse_status, evidence = sparse_reference(row, groups[spec], conventional[spec[:2]])
            if sparse_status and not details.get("comparable_subset_supports_price", False):
                status = sparse_status
                details.update(evidence)
        if listing in REPORTED_EXCLUSIONS:
            status = "documented_invalid"
            details["documented_reason"] = "Installment ad without a verified full cash price"
        elif (row.asking_price_ils == 1234567
              or (row.asking_price_ils in {12345, 123456} and row.asking_price_ils == row.audit_mileage_km)):
            status = "placeholder_price"
        results.append({"status": status, "price_equals_mileage": row.asking_price_ils == row.audit_mileage_km,
                        **details})
    return pd.DataFrame(results, index=rows.index)


def evaluate_models(train, test, train_audit, test_audit, config, test_counts, splitter):
    features = config["data"]["features"]
    folds = list(splitter.split(train, groups=train[GROUP]))
    fold_data = []
    for fit_index, validation_index in folds:
        fit, validation = train.iloc[fit_index], train.iloc[validation_index]
        fold_audit = audit_prices(fit, fit)
        cleaned_fit = fit.loc[~fold_audit.status.isin(QUARANTINED)]
        fold_data.append((fit, cleaned_fit, validation))
    cleaned_train = train.loc[~train_audit.status.isin(QUARANTINED)]
    cohorts = {
        "original_test": test.index,
        "documented_review_test": test.index[test_audit.status.ne("documented_invalid")],
        "price_screened_test": test.index[~test_audit.status.isin(QUARANTINED)],
    }
    if {name: len(indices) for name, indices in cohorts.items()} != test_counts:
        raise ValueError("The evaluation cohorts do not match the audit.")
    results = []
    for name, model, parameters in model_comparison_specs(config["training"]["random_state"]):
        print(f"Evaluating {name}", flush=True)
        for mode, fit in (("original_training", train), ("reviewed_training", cleaned_train)):
            fit_column = 0 if mode == "original_training" else 1
            scores = []
            for fold in fold_data:
                fold_fit, validation = fold[fit_column], fold[2]
                fitted = clone(model).fit(fold_fit[features], fold_fit[PRICE])
                scores.append(mean_absolute_error(validation[PRICE], fitted.predict(validation[features])))
            fitted = clone(model).fit(fit[features], fit[PRICE])
            predictions = pd.Series(fitted.predict(test[features]), index=test.index)
            results.append({
                "model": name, "parameters": parameters, "training": mode, "training_rows": len(fit),
                "grouped_cv_mae_ils": mean(scores), "fold_mae_ils": scores,
                "fold_training_rows": [len(fold[fit_column]) for fold in fold_data],
                **{f"{name}_mae_ils": mean_absolute_error(test.loc[indices, PRICE], predictions.loc[indices])
                   for name, indices in cohorts.items()},
            })
    return results


def model_comparison_specs(seed):
    from src.training.model_factory import build_svr_pipeline
    from src.training.train import model_specs

    linear_name, linear, _ = model_specs(seed, "linear_regression")[0]
    tree_name, tree, _ = model_specs(seed, "decision_tree")[0]
    tuned_tree = clone(tree).set_params(regressor__max_depth=None, regressor__min_samples_leaf=2)
    svr = build_svr_pipeline().set_params(
        regressor__regressor__C=16, regressor__regressor__epsilon=0.1, regressor__regressor__gamma=0.08,
    )
    tree_params = {"criterion": "absolute_error", "max_depth": 12, "min_samples_leaf": 5, "random_state": seed}
    return [
        (linear_name, linear, {"fit_intercept": True}),
        (tree_name, tree, tree_params),
        ("Selected Decision Tree", tuned_tree, dict(tree_params, max_depth=None, min_samples_leaf=2)),
        ("Tuned SVR", svr, {"C": 16, "epsilon": 0.1, "gamma": 0.08}),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument("--data-root", default=project, type=Path, help="Folder containing the private data directory")
    parser.add_argument("--old", required=True, type=Path, help="Team source CSV or ZIP containing it")
    parser.add_argument("--licensed", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare-models", action="store_true", help="Compare model MAE before and after review")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "palestine_cars_price_reviewed_70_30.csv"
    audit_path = args.out / "price_audit_private.csv"
    results_path = args.out / "price_review_results.json"
    if any(path.exists() for path in (csv_path, audit_path, results_path)):
        raise FileExistsError("Choose a new output folder to keep earlier review files intact.")

    config = yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8"))
    features = config["data"]["features"]
    frozen = args.data_root / "data/processed/palestine_cars_70_30.csv"
    cars = pd.read_csv(frozen)
    raw = read_sources(args.old, args.licensed)
    check = cars.merge(raw, on=KEYS, how="left", validate="one_to_one")
    if not check[PRICE].eq(check.source_price_ils).all():
        raise ValueError("An asking price differs from its source export.")
    if (check[features + [PRICE, GROUP]].isna().any().any() or not check[PRICE].gt(0).all()
            or not check.model_year.between(1886, 2027).all()):
        raise ValueError("Unexpected missing or invalid model data.")
    manifest_train, provenance = load_manifest_training(args.data_root, features, PRICE)
    manifest_order = pd.MultiIndex.from_frame(manifest_train.reset_index()[KEYS].astype({"source_row": "int64"}))
    check = check.set_index(KEYS, drop=False)
    train = check.loc[manifest_order].reset_index(drop=True)
    test = check.loc[check.split.eq("test")].reset_index(drop=True)
    if (len(train) != 4080 or len(test) != REPORTED_TEST_COUNT or not train.split.eq("train").all()
            or set(train[GROUP]) & set(test[GROUP])):
        raise ValueError("Unexpected frozen split or overlapping vehicle groups.")
    if not set(REPORTED_EXCLUSIONS) <= set(test.set_index(KEYS).index):
        raise ValueError("Documented holdout exclusion was not found.")
    if not train[features + [PRICE]].reset_index(drop=True).equals(
        manifest_train[features + [PRICE]].reset_index(drop=True)
    ):
        raise ValueError("The audit dataset and the frozen training manifest disagree.")

    train_audit = audit_prices(train, train)
    test_audit = audit_prices(test, train)
    audit = pd.concat([train.join(train_audit), test.join(test_audit)], ignore_index=True)
    group_prices = audit.groupby(GROUP)[PRICE]
    lowest, highest = group_prices.transform("min"), group_prices.transform("max")
    audit["price_conflict_in_vehicle_group"] = highest.div(lowest).ge(2.5) & highest.sub(lowest).ge(5000)
    audit["included_in_price_reviewed_csv"] = ~audit.status.isin(QUARANTINED)
    cleaned = audit.loc[audit.included_in_price_reviewed_csv, list(cars.columns)]
    original = cars.set_index(KEYS).loc[pd.MultiIndex.from_frame(cleaned[KEYS])].reset_index()[cars.columns]
    if not cleaned.reset_index(drop=True).equals(original):
        raise ValueError("A retained listing differs from the frozen data.")
    if set(cleaned.loc[cleaned.split.eq("train"), GROUP]) & set(cleaned.loc[cleaned.split.eq("test"), GROUP]):
        raise ValueError("A reviewed vehicle group occurs on both sides of the holdout.")

    print(audit.groupby(["split", "status"]).size().to_string(), flush=True)
    metrics = []
    test_counts = {
        "original_test": len(test),
        "documented_review_test": int(test_audit.status.ne("documented_invalid").sum()),
        "price_screened_test": int((~test_audit.status.isin(QUARANTINED)).sum()),
    }
    if args.compare_models:
        from src.training.train import grouped_splitter

        metrics = evaluate_models(
            train, test, train_audit, test_audit, config, test_counts, grouped_splitter(config),
        )
    summary = {
        "frozen_input_sha256": sha256(frozen.read_bytes()).hexdigest(),
        "existing_training_exclusions": provenance["training_exclusions"]["rows"],
        "original_rows": len(cars),
        "prices_matched_to_source_export": len(check),
        "split_groups_in_both_partitions": 0,
        "vehicle_groups_with_large_price_conflicts": audit.loc[audit.price_conflict_in_vehicle_group, GROUP].nunique(),
        "audit_status_counts": {side: rows.status.value_counts().to_dict() for side, rows in audit.groupby("split")},
        "available_mileage": {side: int(rows[MILEAGE].notna().sum()) for side, rows in audit.groupby("split")},
        "reviewed_rows": cleaned.split.value_counts().to_dict(),
        "test_cohorts": test_counts,
        "model_evaluation": metrics,
        "versions": {name: version(name) for name in ("pandas", "scikit-learn")},
    }
    cleaned.to_csv(csv_path, index=False)
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for row in metrics:
        print(row["model"], row["training"], round(row["grouped_cv_mae_ils"], 2),
              round(row["original_test_mae_ils"], 2), round(row["price_screened_test_mae_ils"], 2))


if __name__ == "__main__":
    main()
