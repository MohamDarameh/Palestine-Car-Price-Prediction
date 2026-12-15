# Experimental group split conformal SVR v1

Run from the branch checkout with the project environment (scikit-learn 1.9.1).
Pass --root pointing to the private original checkout on each command if needed.

    python -m src.conformal diagnose
    python -m src.conformal fit
    python -m src.conformal evaluate
    python -m streamlit run app/app.py

Fit writes local models/conformal_v1.joblib and conformal_v1.json. Back up this pair before rebuilding.
The code pins the calibration JSON digest, which binds the model bytes, data hashes and sklearn version.
Review a different build independently before changing PIN. Never adopt an untrusted printed hash.
Use the same preprocessing source and dependencies. Evaluation verifies the frozen release.
The approved tuned_svr.joblib stays the default. Its tuning used the entire training set, so v1
uses the fixed factory RBF SVR with standardized targets and fresh preprocessing instead.

## Design

Use manifest order and training exclusions. Ignore embedded split labels (446 disagreements).
Seed 42 reserves 677 of 3382 training groups (808 listings), leaving 3272 fitting rows.
Four-fold grouped fitting-only validation gave MAE 5807, 10314, 16291 and 45635 ILS
in predicted price bands ending at 50k, 100k, 150k and infinity. Use scale
$s(p)=\max(50000,p)$ for nonnegative prediction p to allow wider expensive-car intervals
without collapsing low-price widths. Mean absolute error divided by scale was 0.222,
0.130 and 0.106 for zero, 1–3 and 4+ identical normalized four-feature fitting rows
in each fold. Support merits further modeling. This version avoids requiring private
lookup tables at inference. Test a support-adjusted scale on fresh groups before deployment.

For each calibration vehicle take $S_g=\max_i |y_i-p_i|/s(p_i)$.
Use the 611th smallest score ($\lceil0.9(677+1)\rceil$), q = 0.298601.
Return $[\max(0,p-qs(p)),p+qs(p)]$ in ILS. Clipping respects nonnegative prices.
The UI rounds endpoints outward. A prediction interval concerns future asking prices.
A confidence interval for the conditional mean addresses uncertainty in estimating an average.

Conditional on the fitting procedure, exchangeable complete calibration and future groups
give a uniform randomized rank for the new maximum, hence at least 90% marginal simultaneous
coverage within a new group (ties conservative). Dependence inside groups is allowed.
This does not imply listing-weighted, subgroup or individual protection. Incorrect linkage,
different group sizes across populations, exclusions, drift, previous project decisions
using these data and user-selected queries may break exchangeability. No guarantee for arbitrary inputs.

## Original holdout, frozen before scoring

1451 of 1643 groups fully covered (88.31%). Listing coverage 88.84% across 1748 rows.
Mean and median widths 47425 and 37896 ILS. Point MAE 12982 ILS.

| Actual ILS (upper exclusive) or exact fitting count | n | Coverage |
|---|---:|---:|
| <50k |713|88.64%|
| 50–100k |677|92.91%|
| 100–150k |220|85.91%|
| 150–200k |81|83.95%|
| ≥200k |57|61.40%|
| unseen |548|73.91%|
| 1–3 |449|93.10%|
| 4+ |751|97.20%|

Keep experimental. Do not retune against this test. Obtain fresh representative groups
for independent validation and use separate group calibration strata for support if adequately populated.
