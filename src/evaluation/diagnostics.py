"""Public, aggregate diagnostics for the frozen primary cohort."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from .extended import compare, load_original_test

ROOT = Path(__file__).resolve().parents[2]
SVR = "Tuned SVR"
BLUE, GOLD, INK = "#086885", "#d88026", "#142e45"
# reports/final-model-evaluation.md, selected tree from docs/linear-and-tree.md
CV = {"Training-median baseline": 31862.48, "Linear Regression": 13557.13,
      "Tuned Decision Tree": 13279.26, "Tuned Random Forest": 11734.15,
      "Tuned XGBoost": 11393.33, SVR: 10286.46}


def inputs():
    predictions = {}
    compare(ROOT, primary_predictions=predictions)
    actual = load_original_test(ROOT).asking_price_ils
    predicted = predictions[SVR].loc[actual.index]
    reports = ROOT / "reports"
    scores = pd.read_csv(reports / "extended-evaluation.csv")
    scores = scores.query("cohort == 'Primary' and status == 'Matched'").set_index("model")
    groups = pd.read_csv(reports / "error_analysis/groups.csv")
    groups = groups[groups.predictor == SVR]
    mae = (predicted - actual).abs().mean()
    if (len(actual) != 1748 or not scores.rows.eq(1748).all()
            or not np.isclose(scores.loc[SVR, "mae_ils"], mae)
            or not np.isclose(groups.query("dimension == 'overall'").mae_ils.item(), mae)):
        raise ValueError("Inconsistent primary evaluation")
    scores = scores.loc[[m for m in CV if m != "Tuned Decision Tree"]].copy()
    scores.loc["Tuned Decision Tree", ["mae_ils", "rmse_ils"]] = [14769.69, 28550.90]
    scores["cv"] = pd.Series(CV)
    return actual.to_numpy(), predicted.to_numpy(), groups, scores.sort_values("mae_ils")


def panel(title, subtitle):
    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    fig.suptitle(title, fontsize=19, weight="bold", color=INK)
    ax.set_title(subtitle, fontsize=11, color="#415970", pad=16)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return ax


def render(folder, actual, predicted, groups, scores, dpi=300):
    if not np.isfinite([actual, predicted]).all():
        raise ValueError("Nonfinite prices")
    folder.mkdir(parents=True, exist_ok=True)
    residual = predicted - actual
    cohort = f"Tuned SVR   /   Original holdout   /   n = {len(actual):,}"
    sign = "Residual = predicted − actual (ILS)"

    def save(ax, name):
        ax.figure.savefig(folder / (name + ".png"), dpi=dpi)
        ax.figure.clear()

    for i, (x, y, title) in enumerate([
        (actual, predicted, "Actual and predicted asking prices"),
        (predicted, residual, "Signed errors by predicted price")
    ]):
        ax = panel(title, cohort + "   /   10,000 ILS bins")
        def edges(values):
            low = min(0, np.floor(values.min()/10000))
            return np.arange(low, max(0, np.floor(values.max()/10000)) + 2) * 10000

        bins = [edges(x), edges(y)]
        if i == 0:
            bins = [edges(np.concatenate([x, y]))] * 2
        mesh = ax.hist2d(x, y, bins=bins, norm=LogNorm(), cmap="viridis_r")[-1]
        ax.figure.colorbar(mesh, ax=ax, label="Listings per cell (log scale)")
        if i:
            ax.axhline(0, color="#bd3846", ls="--", label="Zero error")
            ax.set(xlabel="Predicted price (ILS)", ylabel=sign)
        else:
            ax.plot(bins[0], bins[0], color="#bd3846", ls="--", label="Perfect prediction")
            ax.set(xlabel="Actual asking price (ILS)", ylabel="Predicted price (ILS)", aspect="equal")
        ax.legend(frameon=False, loc="upper left")
        save(ax, ["01-fit", "02-residuals"][i])

    for i, values in enumerate([residual, abs(residual)]):
        ax = panel(["Signed error distribution", "Absolute error distribution"][i],
                   cohort + "   /   5,000 ILS bins")
        start = min(0, np.floor(values.min()/5000))
        bins = np.arange(start, np.floor(values.max()/5000)+2)*5000
        ax.hist(values, bins=bins, color=BLUE, rwidth=.93)
        ax.set(xlabel="Absolute error (ILS)" if i else sign, ylabel="Listings")
        ax.axvline(np.median(values), color=GOLD, ls="--",
                   label=f"Median {np.median(values):,.0f} ILS")
        ax.legend(frameon=False)
        save(ax, ["03-signed", "04-absolute"][i])

    for dim, title, order, name in [
        ("price", "MAE by actual asking price (ILS)", ["<50k","50-<100k","100-<150k","150-200k",">200k"], "05-price"),
        ("coverage", "MAE by training coverage", ["exact","known pair only","unseen pair"], "06-coverage"),
        ("make", "MAE by manufacturer", None, "07-make")
    ]:
        frame = groups[groups.dimension == dim].set_index("group")
        if order:
            frame = frame.loc[order]
            if frame.rows.sum() != len(actual):
                raise ValueError("Incomplete groups")
        else:
            frame = frame[frame.rows >= 30].sort_values("mae_ils")
        labels = [f"{g}   (n={n:,})" for g, n in frame.rows.items()]
        ax = panel(title, cohort + ("" if order else "   /   ≥30 listings per make"))
        bars(ax, labels, [("MAE", frame.mae_ils)], "MAE (ILS)")
        save(ax, name)

    labels = [m.replace("Tuned ", "").replace("Training-median baseline", "Median baseline")
              .replace("Decision Tree", "Decision Tree*") for m in scores.index]
    for name, title, keys in [
        ("08-errors", "Holdout error by model", [("MAE","mae_ils"), ("RMSE","rmse_ils")]),
        ("09-validation", "Grouped validation and holdout MAE", [("Five-fold CV","cv"), ("Holdout","mae_ils")])
    ]:
        ax = panel(title, "Original holdout   /   n = 1,748   /   *Selected tree from published project scores")
        bars(ax, labels, [(label, scores[key]) for label,key in keys], "Error (ILS)")
        save(ax, name)

    ax = panel("Predictions within each asking-price tolerance",
               "Nonzero targets   /   n = 1,748   /   Selected tree rates unavailable")
    valid = scores.dropna(subset=["within_10_percent"])
    bars(ax, [label for label in labels if "*" not in label],
         [(f"±{p}%", valid[f"within_{p}_percent"]) for p in (10,20,30)], "Listings (%)", True)
    save(ax, "10-tolerance")


def bars(ax, labels, series, unit, percent=False):
    y = np.arange(len(labels))
    height = .8 / len(series)
    for i, (label, values) in enumerate(series):
        pos = y + (i - (len(series)-1)/2)*height
        rects = ax.barh(pos, values, height*.91, label=label, color=[BLUE,GOLD,"#537969"][i])
        ax.bar_label(rects, fmt="{:.1f}%" if percent else "{:,.0f}", padding=4, fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100 if percent else ax.get_xlim()[1]*1.11)
    ax.set_xlabel(unit)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9ed")
    if len(series)>1:
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.13), ncol=len(series), frameon=False)


if __name__ == "__main__":
    render(ROOT / "reports/diagnostics", *inputs())
