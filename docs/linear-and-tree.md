# PAL-13 Linear Regression and Decision Tree

Both models use the shared preprocessing pipeline and frozen PAL-9 split. Five grouped validation folds keep listings from the same vehicle together. Mean absolute error is reported in ILS. Linear Regression uses ordinary least squares. The Decision Tree uses absolute error, a maximum depth of 12, at least five samples per leaf, and the project seed. These settings were chosen before scoring the holdout.

From the repository root with the three private PAL-9 input files in their usual locations:

```powershell
python -m src.training.train --real-data --model linear_regression
python -m src.training.train --real-data --model decision_tree
```

Each command fits on the 4,080 training listings after validation and checks a prediction after reloading. It writes a fitted pipeline and validation metadata under `models/`. Score each model on the original holdout with the shared evaluator:

```powershell
python -m src.evaluation.score_holdout --model real_training_only_linear_regression.joblib
python -m src.evaluation.score_holdout --model real_training_only_decision_tree.joblib
```

## Results (MAE in ILS)

| Model | Five grouped validation folds, mean | Original holdout (1,748 listings) |
| --- | ---: | ---: |
| Linear Regression | 13,557.13 | 16,738.01 |
| Decision Tree | 14,260.36 | 15,807.02 |

The optional review flags were unavailable for this run, so these holdout scores use all 1,748 listings.
