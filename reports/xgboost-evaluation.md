# PAL-15: real-only XGBoost tuning and original holdout evaluation

Run date: 2026-12-13. Training: 4,080 listings. Original holdout: 1,748
listings. No synthetic augmentation was used. The PAL-9 final manifest, rather
than the older embedded `split` column, determines membership. No datasets,
exclusions, or existing team reports were modified.

## Method and branch review

The implementation follows the available `shared-training-evaluation` code at
`3bfac51`: `GridSearchCV`, negative MAE, five shuffled vehicle-group folds with
seed 42, fold-local preprocessing, and refitting the selected full pipeline on
all training rows. Only XGBoost is tuned here; the RF/SVR workflow is unchanged.
Remote branch heads were listed, but fetching newer code was declined. Thus
this report does not claim compatibility with the latest PAL-18/PAL-20 code.
Fold sizes and median scores match the locally available PAL-16 report; exact
listing-level fold equivalence to newer work remains unverified.

Twenty-five configurations were declared before test scoring: the unchanged
100-tree default, plus 24 combinations of `n_estimators` (200, 500), `max_depth`
(3, 5, 7), `learning_rate` (0.03, 0.1), and `min_child_weight` (1, 5), with
`subsample=0.9`, `colsample_bytree=0.9`, and `reg_lambda=5`. The selected settings
were 500 trees, depth 7, learning rate 0.1, child weight 1, with those fixed
regularization/sampling values. Other settings remain those of the existing
factory (squared-error objective, histogram trees, seed 42, one XGBoost thread).

## Training validation (used for selection)

| Fold | Validation listings | Median baseline MAE (ILS) | Default XGBoost MAE (ILS) | Tuned XGBoost MAE (ILS) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 808 | 30,893.90 | 12,595.49 | 12,602.61 |
| 2 | 816 | 33,123.99 | 11,068.72 | 11,031.83 |
| 3 | 831 | 31,423.34 | 11,391.86 | 11,145.00 |
| 4 | 810 | 32,573.31 | 12,138.78 | 11,667.15 |
| 5 | 815 | 31,297.85 | 10,669.09 | 10,520.08 |
| Unweighted mean | | 31,862.48 | 11,572.79 | 11,393.33 |
| Population standard deviation | | 842.20 | 702.81 | 706.01 |

Mean validation MAE decreased by 179.45 ILS (about 1.55%). This is a modest
improvement in the search objective, not proof of a statistically significant
or universal improvement. Fold 1 worsened slightly. The selected model's pooled
OOF MAE is 11,389.86 ILS; it differs from the unweighted fold mean because fold
sizes differ. These diagnostics reuse the tuning folds and are not nested CV.

## Original final holdout (scored after freezing selection)

The pipeline was fitted on training only, saved, reload-verified, and hashed
before holdout scoring. The separate scoring command performs no tuning or
fitting and checks artifact/data hashes. No settings were changed after scoring.

| Metric | Original holdout, 1,748 listings |
| --- | ---: |
| MAE (ILS) | 12,968.66 |
| RMSE (ILS) | 25,952.76 |
| R² | 0.7598 |
| Mean absolute percentage error | 26.81% |
| Median absolute percentage error | 12.28% |
| Predictions within ±10% of asking price | 42.11% |
| Predictions within ±20% of asking price | 69.16% |

Percentage errors use the recorded asking price as the denominator. All 1,748
holdout prices are positive and finite. MAPE is sensitive to low asking prices;
it is not classification accuracy, and R² is not an accuracy percentage.

No post-review exclusions were applied. The private `listing_review_flags.csv`
used for the team's 1,747-row reviewed evaluation is missing locally. Do not
directly rank this original-holdout score against that reviewed column. No
winning model across the project is selected by this work.

## Artifacts and handoff

Private, Git-ignored outputs under `models/`:

- `tuned_xgboost.joblib`: full fitted preprocessing + regressor pipeline.
- `tuned_xgboost.json`: frozen selection metadata, data/model hashes, versions,
  parameter grid, fold results, OOF metrics. `final_test_evaluated=false` records
  the state at selection time; the separate final-evaluation file records the
  subsequent scoring without altering this frozen metadata.
- `xgboost_tuning_candidates.csv`: all 25 candidates and per-fold MAE.
- `xgboost_oof_predictions.csv`: private listing-level training diagnostics.
- `xgboost_original_holdout_evaluation.json`: aggregate original-holdout results.
- `xgboost_original_holdout_predictions.csv`: private holdout diagnostics.

The previous `real_training_only_xgboost.*` baseline artifacts are preserved.
The new tuned artifact is for team comparison/handoff, not automatic app-model
selection. Future tuning requires a new evaluation protocol, not repeated use
of this now-scored holdout.
