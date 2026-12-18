"""Grouped split conformal SVR v1. Run with python -m src.conformal fit|evaluate."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.data.data_loader import GROUP, load_manifest_holdout, load_manifest_training
from src.data.preprocessing import normalize_model_names
from src.training.model_factory import build_svr_pipeline
from src.deployment_assets import model_path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/conformal_v1.joblib"
META = ROOT / "models/conformal_v1.json"
PIN = "46dd73c24463fd49411fcca05fb1a55f19fa32248ccdc00b4fbea1a60da571ad"
X = ["make", "model", "model_year", "fuel_type"]
Y = "asking_price_ils"


def partition(train):
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    a, b = next(split.split(train, groups=train[GROUP]))
    return train.iloc[a], train.iloc[b]


def support(train, rows):
    keys = normalize_model_names(train).groupby(X).size()
    counts = keys.reindex(pd.MultiIndex.from_frame(normalize_model_names(rows)[X]), fill_value=0)
    return np.where(counts == 0, "unseen", np.where(counts < 4, "1-3", "4+"))


def center(model, rows):
    return np.maximum(0, model.predict(rows[X]))


def scale(p):
    return np.maximum(50000, p)


def quantile(scores, groups):
    maxima = pd.Series(np.asarray(scores)).groupby(np.asarray(groups)).max()
    k = (9 * (len(maxima) + 1) + 9) // 10
    if k > len(maxima) or not np.isfinite(scores).all() or pd.isna(groups).any():
        raise ValueError("Invalid calibration sample")
    return float(np.sort(maxima)[k-1])


def bounds(p, q):
    radius = q * scale(p)
    return np.maximum(0, p-radius), p+radius


def diagnose(fit):
    parts = []
    for a, b in GroupKFold(4).split(fit, groups=fit[GROUP]):
        tr, val = fit.iloc[a], fit.iloc[b]
        model = build_svr_pipeline().fit(tr[X], tr[Y])
        p = center(model, val)
        error = abs(val[Y].to_numpy()-p)
        parts.append(pd.DataFrame(dict(price=pd.cut(p, [-1,50000,100000,150000,np.inf]),
                                       support=support(tr,val), error=error, scaled=error/scale(p))))
    data = pd.concat(parts)
    for key in ("price", "support"):
        print(data.groupby(key, observed=True).agg(n=("error","size"), mae=("error","mean"),
                                                   relative=("scaled","mean")))


def train_model(root, diagnostic):
    train, provenance = load_manifest_training(root, X, Y)
    fit, cal = partition(train)
    if diagnostic:
        return diagnose(fit)
    model = build_svr_pipeline().fit(fit[X], fit[Y])
    p = center(model, cal)
    q = quantile(abs(cal[Y].to_numpy()-p)/scale(p), cal[GROUP])
    joblib.dump(model, MODEL)
    info = dict(version=1, sklearn=sklearn.__version__, provenance=provenance,
                fit_rows=len(fit), calibration_groups=cal[GROUP].nunique(),
                q=q, model_hash=sha256(MODEL.read_bytes()).hexdigest())
    META.write_bytes(json.dumps(info, sort_keys=True, indent=2).encode())
    print(q, len(fit), len(cal), info["calibration_groups"], sha256(META.read_bytes()).hexdigest())


def verified():
    meta_path = model_path(ROOT, "conformal_v1.json") if META == ROOT / "models/conformal_v1.json" else META
    pipeline_path = model_path(ROOT, "conformal_v1.joblib") if MODEL == ROOT / "models/conformal_v1.joblib" else MODEL
    raw = meta_path.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Unapproved calibration")
    info = json.loads(raw)
    blob = pipeline_path.read_bytes()
    if info["sklearn"] != sklearn.__version__ or sha256(blob).hexdigest() != info["model_hash"]:
        raise ValueError("Incompatible SVR")
    return joblib.load(BytesIO(blob)), info


def evaluate(root):
    model, info = verified()
    train, provenance = load_manifest_training(root, X, Y)
    if provenance != info["provenance"]:
        raise ValueError("Different data release")
    fit, _ = partition(train)
    test, provenance = load_manifest_holdout(root, X, Y)
    if provenance != info["provenance"] or len(test) != 1748:
        raise ValueError("Unexpected test cohort")
    p = center(model, test)
    lo, hi = bounds(p, info["q"])
    y = test[Y].to_numpy()
    report = pd.DataFrame(dict(group=test[GROUP].to_numpy(), hit=(lo<=y)&(y<=hi),
                               width=hi-lo, support=support(fit,test),
                               price=pd.cut(y, [-np.inf,50000,100000,150000,200000,np.inf], right=False)))
    groups = report.groupby("group").hit.all()
    print(len(groups), groups.mean(), "MAE", abs(y-p).mean())
    for key in (np.repeat("all", len(test)), "price", "support"):
        print(report.groupby(key, observed=True).agg(n=("hit","size"), coverage=("hit","mean"),
              mean_width=("width","mean"), median_width=("width","median")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["diagnose","fit","evaluate"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.root)
    else:
        train_model(args.root, args.action == "diagnose")
