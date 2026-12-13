"""Create a private working copy of the used-car data. Python 3.9+, standard library only."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, date
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unicodedata
from zipfile import ZipFile

EXPECTED_SHA256 = "06229ceac56b43d1868668f8a2d7e8f88e923e48d24f0d70c957e76e5097c535"
OLD_NAME = "Palestine_Used_Cars_Real_Ready.csv"
CORE = ("make", "model", "model_year", "fuel_type", "asking_price_ils")
META = ("dataset_source", "source_row", "listing_date", "published_month", "previous_course_split",
        "previous_car_id", "previous_vehicle_group_id", "source_price_status", "source_price_inferred", "audit_mileage_km")
ALIASES = {
    "make": ("make", "brand", "manufacturer", "car_make", "make_name", "brand_name",
             "الماركة", "ماركة", "الشركة المصنعة", "الصانع"),
    "model": ("model", "car_model", "vehicle_model", "model_name", "الموديل", "موديل", "الطراز", "طراز السيارة"),
    "model_year": ("model_year", "manufacture_year", "manufacturing_year", "manufacture_date_year", "production_year",
                   "year_of_make", "year", "سنة الصنع", "سنة الموديل", "سنة التصنيع", "السنة"),
    "mileage_km": ("mileage_km", "odometer_km", "kilometers", "kilometres", "mileage", "odometer", "km",
                   "mileage_miles", "odometer_miles", "الممشى بالكيلومتر", "المسافة المقطوعة", "الممشى", "العداد", "الكيلومترات"),
    "fuel_type": ("fuel_type", "fuel", "fuel_name", "نوع الوقود", "الوقود"),
    "asking_price_ils": ("asking_price_ils", "asking_price_nis", "price_ils", "price_nis", "nis_price", "ils_price",
                         "price_shekel", "asking_price", "price", "السعر بالشيكل", "سعر العرض بالشيكل", "سعر العرض", "السعر"),
    "listing_date": ("listing_date", "published_at", "date_published", "posted_at", "advertisement_date",
                     "ad_date", "date_added", "created_at", "تاريخ الإعلان", "تاريخ النشر", "تاريخ الإضافة"),
    "published_month": ("published_month", "publication_month", "listing_month"),
    "currency": ("price_currency", "currency", "currency_code", "العملة", "عملة السعر"),
    "mileage_unit": ("mileage_unit", "odometer_unit", "وحدة المسافة", "وحدة العداد"),
    "course_split": ("course_split", "split"),
    "car_id": ("car_id",),
    "vehicle_group_id": ("vehicle_group_id", "vehicle_group"),
    "price_status": ("price_status", "asking_price_status", "price_correction_status", "price_quality", "price_basis", "price_method", "price_validation_status", "حالة السعر", "مصدر السعر"),
    "price_inferred": ("price_is_inferred", "is_price_inferred", "price_inferred", "price_was_corrected", "price_corrected", "is_price_corrected", "price_correction_flag", "تصحيح السعر"),
    "data_origin": ("data_origin",),
}
DIGIT_TABLE = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٬٫", "01234567890123456789,.")
MISSING = {"", "na", "n/a", "none", "null", "nan", "unknown", "غير متوفر", "غير محدد", "غير معروف", "-", "—"}
BRANDS = {
    "Volkswagen": ("فولكس فاجن", "فولكسفاغن", "فولكس واجن", "VW"),
    "Hyundai": ("هيونداي", "هونداي", "هنداي"),
    "Kia": ("كيا", "كايا"),
    "Skoda": ("سكودا", "Škoda"),
    "Toyota": ("تويوتا", "تيوتا"),
    "Mercedes-Benz": ("مرسيدس", "مرسيدس بنز", "Mercedes", "Mercedes Benz"),
    "BMW": ("بي ام دبليو", "بي إم دبليو", "B.M.W."),
    "Nissan": ("نيسان",), "Ford": ("فورد",), "Audi": ("اودي", "أودي"),
    "Renault": ("رينو",), "Peugeot": ("بيجو",), "SEAT": ("سيات", "سيت"),
    "Mazda": ("مازدا",), "Honda": ("هوندا",), "Mitsubishi": ("ميتسوبيشي",),
    "Chevrolet": ("شيفروليه", "شفرليت"), "BYD": ("بي واي دي",),
}
MODELS = {
    "Volkswagen": {"Golf": ("جولف", "غولف"), "Caddy": ("كادي", "كادى"),
                   "Golf GTI": ("جولف جي تي آي", "Golf GTI"), "Passat": ("باسات",)},
    "Skoda": {"Octavia": ("أوكتافيا", "أوكتافيه", "كتافيا"), "Fabia": ("فابيا",),
               "Superb": ("سوبيرب",), "Kodiaq": ("كودياك",)},
    "Hyundai": {"Elantra": ("النترا", "إلنترا"), "Tucson": ("توسان",),
                 "Kona": ("كونا",), "Santa Fe": ("سانتافي", "سانتا في"), "Ioniq": ("أيونيك",)},
    "Kia": {"Sportage": ("سبورتاج",), "Sorento": ("سورينتو",),
            "Picanto": ("بيكانتو", "بكانتو"), "Niro": ("نيرو",)},
    "Toyota": {"Corolla": ("كورولا",), "Land Cruiser": ("لاند كروزر", "لاندكروزر"),
               "Land Cruiser 70": ("لاند كروزر 70", "لاندكروزر 70"),
               "RAV4": ("راف فور", "راف 4", "RAV 4")},
    "Peugeot": {"Partner": ("بارتنر",), "Rifter": ("ريفتر",)},
    "Ford": {"Focus": ("فوكس",)}, "Renault": {"Kangoo": ("كانجو", "كانغو")},
    "Nissan": {"Qashqai": ("قشقاي",)},
}
FUEL = {
    "petrol": ("gasoline", "gas", "بنزين"),
    "diesel": ("ديزل", "سولار"),
    "hybrid": ("regular hybrid", "hev", "هايبرد", "هايبريد", "هجين", "هجين عادي"),
    "plug_in_hybrid": ("plug-in hybrid", "plugin hybrid", "phev", "هجين قابل للشحن", "هايبرد بلج ان", "هايبرد plug in"),
    "mild_hybrid": ("mild hybrid", "mhev", "هجين خفيف", "هايبرد خفيف", "مايلد هايبرد"),
    "electric": ("electric vehicle", "battery electric", "ev", "كهرباء", "كهربائي", "كهربائية"),
}
ILS = {"ils", "nis", "n i s", "shekel", "shekels", "شيكل", "شيقل", "שח", "₪"}
KMS = {"km", "kms", "كيلومتر", "كيلومترات", "كم"}
MILES = {"mile", "miles", "mi", "ميل", "اميال"}


def clean_text(value):
    text = unicodedata.normalize("NFKC", str(value or "")).translate(DIGIT_TABLE)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(text.split())


def key(value):
    text = unicodedata.normalize("NFKD", clean_text(value).casefold())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn" and ch != "ـ")
    text = text.translate(str.maketrans({"ى": "ي", "ة": "ه"}))
    text = re.sub(r"[^\w₪]+|_", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def alias_lookup(mapping):
    return {key(alias): canonical for canonical, aliases in mapping.items() for alias in (canonical, *aliases)}


BRAND_LOOKUP = alias_lookup(BRANDS)
MODEL_LOOKUP = {make: alias_lookup(models) for make, models in MODELS.items()}
FUEL_LOOKUP = alias_lookup(FUEL)
MISSING_KEYS = {key(value) for value in MISSING}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(file)


def hash_stream(file):
    h = hashlib.sha256()
    for chunk in iter(lambda: file.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def column_mapping(headers, overrides):
    indexed = defaultdict(list)
    for header in headers:
        indexed[key(header)].append(header)
    mapping = {}
    if not set(overrides) <= set(ALIASES):
        raise ValueError(f"Unknown standardized fields: {sorted(set(overrides) - set(ALIASES))!r}")
    for field, aliases in ALIASES.items():
        if field in overrides:
            if overrides[field] not in headers:
                raise ValueError(f"Configured header {overrides[field]!r} is missing.")
            mapping[field] = overrides[field]
            continue
        for alias in aliases:
            matches = indexed[key(alias)]
            if len(matches) == 1:
                mapping[field] = matches[0]
                break
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Multiple fields refer to the same CSV column.")
    return mapping


def load_table(blob, overrides):
    try:
        body = blob.decode("utf-8-sig")
    except UnicodeDecodeError:
        body = blob.decode("cp1256")
    first = body.splitlines()[0]
    delimiter = max((",", ";", "\t"), key=first.count)
    table = csv.DictReader(io.StringIO(body), delimiter=delimiter)
    headers = table.fieldnames or []
    if len(set(headers)) != len(headers):
        raise ValueError("CSV contains duplicate column headers.")
    return headers, column_mapping(headers, overrides), list(table)


def select_official_table(archive, overrides, member):
    with ZipFile(archive) as bundle:
        names = [n for n in bundle.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")]
        if member:
            if member not in names:
                raise ValueError(f"CSV member {member!r} is absent. Available CSVs: {names!r}")
            names = [member]

        matches, inspected = [], []
        for name in names:
            try:
                headers, mapping, rows = load_table(bundle.read(name), overrides)
            except (UnicodeError, ValueError, IndexError) as exc:
                inspected.append(f"{name}: {exc}")
                continue
            missing = set(CORE) - set(mapping)
            inspected.append(f"{name}: headers={headers!r}; unmapped={sorted(missing)!r}")
            if not missing and rows:
                matches.append((name, mapping, rows))
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Multiple CSVs match the vehicle schema: {[m[0] for m in matches]!r}. Choose --member.")
        raise ValueError("Could not recognize the licensed vehicle CSV.\n" + "\n".join(inspected))


def number(value, units, currency=False):
    text = clean_text(value)
    if not key(text) or key(text) in MISSING_KEYS:
        raise ValueError("missing")
    suffix = re.match(r"^([+\-]?[\d,. ]+)\s*(.*?)$", text)
    if currency and text.startswith("₪"):
        return number(text[1:] + " ₪", units, True)
    if suffix is None:
        raise ValueError("not a single number")
    magnitude, label = suffix.groups()
    normalized_label = key(label)
    scale = 1
    if normalized_label in {"الف", "alaf", "k"}:
        normalized_label = ""
        scale = 1000
    if normalized_label and normalized_label not in units:
        raise ValueError("unrecognized unit or currency")
    magnitude = magnitude.strip()
    if "," in magnitude or " " in magnitude:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?", magnitude):
            raise ValueError("ambiguous numeric separator")
        magnitude = magnitude.replace(",", "").replace(" ", "")
    elif re.fullmatch(r"\d{1,3}\.\d{3}", magnitude) and not magnitude.endswith(".000"):
        raise ValueError("ambiguous decimal or thousands separator")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", magnitude):
        raise ValueError("invalid number")
    return Decimal(magnitude) * scale, normalized_label


def normalize_date(value):
    text = clean_text(value)
    if not text or key(text) in MISSING_KEYS:
        return ""
    try:
        return date.fromisoformat(text.split("T")[0].split(" ")[0]).isoformat()
    except ValueError:
        day_first = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-]\d{4}", text)
        if day_first and all(1 <= int(v) <= 12 for v in day_first.groups()) and day_first[1] != day_first[2]:
            return ""
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(text, fmt).date().isoformat()
            except ValueError:
                continue
    return ""


def infer_price_unit(header, unit_flag):
    h = key(header)
    return bool(set(h.split()) & {"ils", "nis", "shekel", "بالشيكل", "شيكل"}) or unit_flag


def infer_mileage_unit(header, unit_flag):
    h = key(header)
    if set(h.split()) & {"mile", "miles", "mi", "ميل"}:
        return "miles"
    if set(h.split()) & {"km", "kms", "كيلومتر", "كيلومترات", "kilometers", "kilometres", "كم", "بالكيلومتر", "الكيلومترات"} or unit_flag:
        return "km"
    return ""


def optional_mileage(values, mapping, assume_km):
    """Positive odometer for private linkage only. Invalid never blocks a row."""
    try:
        n, inline = number(values.get("mileage_km"), KMS | MILES)
        explicit = key(values.get("mileage_unit"))
        unit = explicit or inline or infer_mileage_unit(mapping.get("mileage_km", ""), assume_km)
        if explicit and inline and (explicit in MILES) != (inline in MILES):
            return ""
        if unit in MILES:
            n = (n * Decimal("1.609344")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        if unit not in KMS | MILES or n <= 0 or n % 1 != 0:
            return ""
        return str(int(n))
    except ValueError:
        return ""


def normalize_table(rows, mapping, source, brand_keys, model_keys, price_flag=False, mileage_flag=False):
    output, review, changes = [], [], []
    excluded_synthetic = 0
    for index, raw in enumerate(rows, start=2):
        values = {field: clean_text(raw.get(header)) for field, header in mapping.items()}
        if key(values.get("data_origin")) in {"synthetic", "generated", "augmented"}:
            excluded_synthetic += 1
            continue

        normalized = dict(values)
        make = values["make"]
        canonical_make = brand_keys.get(key(make), BRAND_LOOKUP.get(key(make), make))
        model = values["model"]
        canonical_model = MODEL_LOOKUP.get(canonical_make, {}).get(key(model), model)
        canonical_model = model_keys.get((key(canonical_make), key(canonical_model)), canonical_model)
        normalized.update(make=canonical_make, model=canonical_model, fuel_type=FUEL_LOOKUP.get(key(values["fuel_type"]), ""))
        issues = []
        for name in ("make", "model"):
            if key(normalized[name]) in MISSING_KEYS:
                issues.append(f"{name}: missing")
        if not normalized["fuel_type"]:
            issues.append("fuel_type: missing or unrecognized")

        for field in ("model_year", "asking_price_ils"):
            try:
                units = ILS if field == "asking_price_ils" else set()
                amount, inline = number(values[field], units, currency=field == "asking_price_ils")
                if field == "model_year" and (amount % 1 != 0 or not 1886 <= amount <= date.today().year + 1):
                    raise ValueError("invalid year")
                if field == "asking_price_ils":
                    raw_unit = key(values.get("currency"))
                    if raw_unit and raw_unit not in ILS:
                        raise ValueError("non-ILS or unrecognized currency")
                    if not (raw_unit or inline or infer_price_unit(mapping[field], price_flag)):
                        raise ValueError("currency not stated")
                    if amount <= 0 or amount % Decimal("0.01") != 0:
                        raise ValueError("invalid asking price")
                normalized[field] = format(amount.normalize(), "f")
            except ValueError as exc:
                issues.append(f"{field}: {exc}")

        listing_date = normalize_date(values.get("listing_date"))
        month = values.get("published_month", "")
        if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", month):
            month = listing_date[:7]
        row = {field: normalized[field] for field in CORE}
        meta = {
            "dataset_source": source, "source_row": index, "listing_date": listing_date, "published_month": month,
            "previous_course_split": values.get("course_split", "") if source == "previous_local" else "",
            "previous_car_id": values.get("car_id", "") if source == "previous_local" else "",
            "previous_vehicle_group_id": values.get("vehicle_group_id", "") if source == "previous_local" else "",
            "source_price_status": values.get("price_status", ""),
            "source_price_inferred": values.get("price_inferred", ""),
            "audit_mileage_km": optional_mileage(values, mapping, mileage_flag),
        }
        row.update(meta)
        if not issues and month and int(row["model_year"]) > int(month[:4]) + 1:
            issues.append("model_year: implausible relative to listing date")
        if issues:
            review.append(dict({field: values[field] for field in CORE}, **meta, issues="; ".join(issues)))
            continue
        for field in CORE:
            if values[field] != row[field]:
                changes.append(dict(dataset_source=source, source_row=index, field=field, original=values[field], normalized=row[field]))
        output.append(row)

    return output, review, changes, excluded_synthetic


def spec(row):
    return (key(row["make"]), key(row["model"]), row["model_year"], row["fuel_type"])


def exact_key(row):
    odometer = row["audit_mileage_km"]
    if odometer:
        return (*spec(row), "verified_format_km", odometer, row["asking_price_ils"])
    return ("no_usable_mileage", row["dataset_source"], row["source_row"])


def duplicate_reports(rows):
    # Prefer existing local records, particularly the original test records.
    kept, exact, possible = {}, [], []
    for row in sorted(rows, key=lambda r: (r["dataset_source"] == "previous_local" and r["previous_course_split"] == "test", r["dataset_source"] == "previous_local", r["listing_date"] or r["published_month"]), reverse=True):
        code = exact_key(row)
        if code in kept:
            reference = kept[code]
            exact.append(dict(row, kept_source=reference["dataset_source"], kept_row=reference["source_row"],
                              reason="same four inputs, observed mileage and asking price; possible duplicate"))
        else:
            kept[code] = row
    by_spec = defaultdict(list)
    for row in kept.values():
        by_spec[spec(row)].append(row)
    for group in by_spec.values():
        prior = [r for r in group if r["dataset_source"] == "previous_local"]
        new = [r for r in group if r["dataset_source"] == "Cars4Sale.ps"]
        for a in prior:
            for b in new:
                if not (a["audit_mileage_km"] and b["audit_mileage_km"]):
                    continue
                km_gap = abs(int(a["audit_mileage_km"]) - int(b["audit_mileage_km"]))
                p, q = Decimal(a["asking_price_ils"]), Decimal(b["asking_price_ils"])
                price_gap = max(p, q) / min(p, q) - 1
                if km_gap <= 2000 and price_gap <= Decimal("0.05"):
                    possible.append(dict(make=a["make"], model=a["model"], model_year=a["model_year"],
                                         fuel_type=a["fuel_type"], previous_row=a["source_row"], licensed_row=b["source_row"],
                                         mileage_gap_km=km_gap, relative_price_gap=round(price_gap, 4),
                                         previous_course_split=a["previous_course_split"]))
    return list(kept.values()), exact, possible


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            safe = {
                name: "'" + val if isinstance(val, str) and val.startswith(("=", "+", "-", "@", "\t", "\r")) else val
                for name, val in row.items()
            }
            writer.writerow(safe)


def run(args):
    archive = args.zip
    if archive is None:
        print("Use the original downloaded Cars4Sale ZIP. Type its path or drag it into this window.")
        raw = input("ZIP file: ").strip().strip('"').strip("'")
        archive = Path(raw)
    actual_hash = sha256(archive)
    if actual_hash.lower() != args.sha256.lower():
        raise ValueError(f"ZIP hash does not match. Actual SHA-256: {actual_hash}")
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists. Use a different --out folder to keep earlier results.")
    overrides = json.loads(args.columns.read_text(encoding="utf-8-sig")) if args.columns else {}
    member, new_map, licensed_raw = select_official_table(archive, overrides, args.member)
    if not infer_price_unit(new_map["asking_price_ils"], args.assume_ils) and "currency" not in new_map:
        if args.zip is None:
            args.assume_ils = input("Do the dictionary and export confirm that price is in ILS? [y/N]: ").strip().lower() == "y"
    _, old_map, old_raw = load_table(args.old.read_bytes(), {})
    if set(CORE) - set(old_map):
        raise ValueError("The earlier dataset is missing required fields.")
    if args.prepare_model:
        if "course_split" not in old_map:
            raise ValueError("Earlier listings need course_split or split.")
        field = old_map["course_split"]
        for index, row in enumerate(old_raw, start=2):
            label = (row.get(field) or "").strip().casefold()
            if label not in {"train", "test"}:
                raise ValueError(f"Invalid previous split on row {index}.")
            row[field] = label
    brand_keys = {key(r[old_map["make"]]): clean_text(r[old_map["make"]]) for r in old_raw}
    model_keys = {(key(r[old_map["make"]]), key(r[old_map["model"]])): clean_text(r[old_map["model"]]) for r in old_raw}
    old, old_review, old_changes, old_synthetic = normalize_table(old_raw, old_map, "previous_local", brand_keys, model_keys)
    new, new_review, new_changes, new_synthetic = normalize_table(licensed_raw, new_map, "Cars4Sale.ps", brand_keys, model_keys,
                                                                 args.assume_ils, args.assume_km)
    ready, exact, possible = duplicate_reports(old + new)
    assert len(ready) + len(exact) + len(old_review) + len(new_review) + old_synthetic + new_synthetic == len(old_raw) + len(licensed_raw)
    assert len({exact_key(row) for row in ready}) == len(ready)
    assert all(set(CORE + META) == set(row) and all(row[field] for field in CORE) for row in ready)

    summary = {
        "verified_original_zip_sha256": actual_hash,
        "cars4sale_csv_member": member, "cars4sale_detected_columns": new_map,
        "cars4sale_rows_read": len(licensed_raw), "cars4sale_rows_before_dedup": len(new),
        "previous_rows_read": len(old_raw), "previous_rows_before_dedup": len(old),
        "rows_with_missing_or_invalid_required_values": len(old_review) + len(new_review),
        "required_value_issues_by_source": {
            src: dict(Counter(issue for row in old_review + new_review if row["dataset_source"] == src
                              for issue in row["issues"].split("; ")))
            for src in ("previous_local", "Cars4Sale.ps")
        },
        "rows_already_marked_synthetic_excluded": old_synthetic + new_synthetic,
        "exact_matches_held_for_review": len(exact), "possible_near_matches_across_sources": len(possible),
        "working_rows": len(ready), "working_rows_by_source": dict(Counter(r["dataset_source"] for r in ready)),
        "cars4sale_working_rows_by_published_month": dict(sorted(Counter(r["published_month"] or "unknown" for r in ready if r["dataset_source"] == "Cars4Sale.ps").items())),
        "working_rows_without_listing_date": sum(not row["listing_date"] for row in ready),
        "assume_ils_from_dictionary": args.assume_ils, "assume_km_from_dictionary": args.assume_km,
        "cars4sale_price_quality_columns": {name: new_map[name] for name in ("price_status", "price_inferred") if name in new_map},
        "cars4sale_price_unit_from_header": infer_price_unit(new_map["asking_price_ils"], False),
        "cars4sale_mileage_unit_from_header": infer_mileage_unit(new_map.get("mileage_km", ""), False),
        "cars4sale_rows_kept_before_dedup_without_usable_odometer": sum(not r["audit_mileage_km"] for r in new),
        "odometer_is_optional_linkage_only": True,
        "model_split_requested": args.prepare_model, "rows_imputed": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        write_csv(staging / "palestine_cars_working.csv", ready, CORE + META)
        write_csv(staging / "review_required_values.csv", old_review + new_review, CORE + META + ("issues",))
        write_csv(staging / "review_exact_matches.csv", exact, CORE + META + ("kept_source", "kept_row", "reason"))
        write_csv(staging / "review_possible_relists.csv", possible, ("make", "model", "model_year", "fuel_type", "previous_row",
                  "licensed_row", "mileage_gap_km", "relative_price_gap", "previous_course_split"))
        write_csv(staging / "normalization_log.csv", old_changes + new_changes, ("dataset_source", "source_row", "field", "original", "normalized"))
        (staging / "merge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results saved to: {args.out.resolve()}")
    if not new:
        print("No Cars4Sale rows were merged. Check review_required_values.csv and verify the field mapping and units.")
    if args.prepare_model:
        from finalize_model_data import prepare
        prepare(args.out, args.blank_price_flag_is_original, args.inferred_source_rows, args.benchmark)


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, nargs="?", help="Original Cars4Sale archive received by the team")
    parser.add_argument("--old", type=Path, default=base / OLD_NAME)
    parser.add_argument("--out", type=Path, default=base / ("private_results_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--sha256", default=EXPECTED_SHA256, help="Required hash from the provider")
    parser.add_argument("--member", help="Exact internal CSV path if more than one CSV matches")
    parser.add_argument("--columns", type=Path, help="JSON mapping from standard fields to actual headers")
    parser.add_argument("--assume-ils", action="store_true", help="Use only when the supplied data dictionary confirms ILS")
    parser.add_argument("--assume-km", action="store_true", help="Use only when the supplied data dictionary confirms km")
    parser.add_argument("--prepare-model", action="store_true", help="Write the single model dataset and split")
    parser.add_argument("--benchmark", action="store_true", help="Compare real data variants with sklearn")
    parser.add_argument("--blank-price-flag-is-original", action="store_true",
                        help="Only if the provider confirms that blank price-correction flags denote observed prices")
    parser.add_argument("--inferred-source-rows", type=Path,
                        help="Optional source_row CSV to label known inferred prices without excluding them")
    try:
        run(parser.parse_args())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Merge stopped: {exc}\n")


if __name__ == "__main__":
    main()
