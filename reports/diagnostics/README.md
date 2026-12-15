# Regression diagnostics

Run from the repository root with project requirements, frozen private inputs and trusted artifacts as described in the project README.

```powershell
python -m src.evaluation.diagnostics
```

The command reads the committed extended metrics and error groups, obtains in-memory predictions through the existing checked scorer and verifies the SVR MAE against both reports. All figures use the original 1,748-listing holdout. No reviewed subset or individual records are exported. PNGs are 300 dpi (3000 × 1800). The density plots show counts on a logarithmic color scale, including sparse cells. Both histograms retain the full tails. Residual means predicted minus actual asking price, so positive values indicate overestimation.

| Figure | Interpretation |
| --- | --- |
| [01 · Actual and predicted](01-fit.png) | The densest cells track the diagonal at lower prices. Above 200,000 ILS the model underestimates by 43,994 ILS on average. |
| [02 · Residuals](02-residuals.png) | Errors spread out as predicted prices rise. A high estimate can still fall well below the asking price. |
| [03 · Signed errors](03-signed.png) | The median prediction is 2,525 ILS too high, while the longer negative tail shows larger extreme underestimates. |
| [04 · Absolute errors](04-absolute.png) | Half of errors are within 6,774 ILS. The 95th percentile reaches 40,380 ILS, explaining why MAE exceeds the median. |
| [05 · Asking price](05-price.png) | MAE rises from 7,932 to 54,068 ILS across the five bands. Only 51 listings exceed 200,000 ILS. The fourth band includes 200,000. |
| [06 · Coverage](06-coverage.png) | MAE is 4.2 times higher for unseen make-model pairs than for exact training matches on make, model, year and fuel. The middle group shares a pair but lacks an exact match. |
| [07 · Manufacturer](07-make.png) | Among makes with at least 30 examples, BMW has the highest MAE. Price and training coverage can differ across makes, so this comparison cannot isolate a manufacturer effect. |
| [08 · Model errors](08-errors.png) | Tuned SVR leads on both metrics. Its RMSE of 22,933 ILS reflects the extra weight on large misses. |
| [09 · Validation](09-validation.png) | Every holdout MAE exceeds grouped CV MAE. SVR increases by 1,734 ILS. Reusing validation folds for tuning can make CV optimistic. |
| [10 · Tolerances](10-tolerance.png) | SVR covers 44.4%, 70.9% and 83.7% at the three cumulative thresholds. All primary targets are nonzero. |

CV uses the unweighted five-fold means in [PAL-20](../final-model-evaluation.md). For the tuned tree, figures 8 and 9 use the [selected tree before price review](../../docs/linear-and-tree.md) instead of PAL-20's original depth-12 tree. Its artifact is missing, so figure 10 omits it. The other learned models use the extended report's tuned variants where applicable.
