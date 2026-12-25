# PAL-13 Linear Regression and Decision Tree

Both models use the shared preprocessing pipeline and frozen PAL-9 split. Five grouped validation folds keep listings from the same vehicle together. Mean absolute error is reported in ILS. Linear Regression uses ordinary least squares. The original Decision Tree uses absolute error, a maximum depth of 12, at least five samples per leaf, and the project seed.

The app uses the selected tree with unrestricted depth and two samples per leaf. Its original test MAE is 14,769.69 ILS. The earlier [PAL-20 comparison](../reports/final-model-evaluation.md) reports the depth-12 tree at 15,807.02 ILS. The [extended evaluation](../reports/extended-evaluation.md) shows the selected tree alongside the other models.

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
| Original depth-12 tree | 14,260.36 | 15,807.02 |

The optional review flags were unavailable for this run, so these holdout scores use all 1,748 listings.

## PAL-17 follow-up on training folds only

Run `python -m src.training.tune_linear_tree` from the repository root with the same three
private inputs. This follow-up came after the PAL-13 test results above. We used the 4,080
training listings, five shuffled vehicle-group folds (seed 42) and mean fold MAE in ILS.
GridSearchCV compares two intercept settings and twelve tree settings using the same
five folds. Each candidate fits a fresh preprocessing pipeline inside each fold. Validation fold sizes
were 808, 816, 831, 810 and 815. SD is the population standard deviation of fold MAE.

Linear Regression retained the intercept. For Decision Tree, the lowest mean MAE came
from unrestricted depth and two samples per leaf, with absolute error and seed 42 fixed.
That reduced validation MAE by 981.10 ILS from the original depth-12, five-sample tree.
SVR still had lower validation MAE (10,286.46 ILS) and is the default model in the app.

The follow-up neither scored the holdout nor replaced any saved pipeline. The original
15,807.02 ILS test MAE belongs to the fixed tree only. The winning validation score
may be optimistic because the same folds were used for selection and comparison.

| Model | Intercept | Depth | Min. leaf | Mean MAE | SD | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | True | - | - | 13557.13 | 673.91 | 14564.29 | 13084.58 | 12976.86 | 14169.59 | 12990.32 |
| Linear Regression | False | - | - | 13564.18 | 700.09 | 14600.03 | 13093.93 | 12956.97 | 14212.26 | 12957.71 |
| Decision Tree | - | None | 2 | 13279.26 | 439.05 | 12994.85 | 13102.08 | 13355.11 | 14093.18 | 12851.07 |
| Decision Tree | - | 16 | 2 | 13441.87 | 529.74 | 13183.53 | 13596.27 | 12755.99 | 14351.65 | 13321.90 |
| Decision Tree | - | None | 5 | 13866.26 | 824.68 | 14722.25 | 13347.11 | 13139.08 | 15008.33 | 13114.51 |
| Decision Tree | - | 16 | 5 | 13950.94 | 598.68 | 14250.76 | 13710.78 | 13663.68 | 14941.12 | 13188.37 |
| Decision Tree | - | 12 | 5 | 14260.36 | 481.72 | 14602.63 | 14025.35 | 13750.56 | 15030.38 | 13892.86 |
| Decision Tree | - | 12 | 2 | 14286.47 | 387.94 | 14051.44 | 14121.99 | 14368.54 | 14998.84 | 13891.54 |
| Decision Tree | - | 12 | 10 | 14922.58 | 419.06 | 15032.16 | 14830.65 | 14303.62 | 15606.43 | 14840.03 |
| Decision Tree | - | 16 | 10 | 14941.82 | 500.17 | 15063.98 | 14687.57 | 14458.35 | 15861.18 | 14638.01 |
| Decision Tree | - | None | 10 | 14997.49 | 497.19 | 15159.89 | 14666.41 | 14491.20 | 15889.89 | 14780.03 |
| Decision Tree | - | 8 | 5 | 15297.32 | 687.22 | 15684.35 | 14863.79 | 14521.34 | 16444.51 | 14972.62 |
| Decision Tree | - | 8 | 2 | 15325.94 | 643.68 | 15444.59 | 14964.63 | 14393.73 | 16342.21 | 15484.52 |
| Decision Tree | - | 8 | 10 | 15734.05 | 438.51 | 15621.04 | 15481.98 | 15220.05 | 16516.06 | 15831.12 |

## Save and evaluate the selected tree

Use the same private files and run these commands from the repository root.

```powershell
python -m src.training.tune_linear_tree --save-tree
python -m src.evaluation.score_holdout --model tuned_decision_tree.joblib
```

The search selected an unrestricted depth and a minimum of two samples per leaf using five grouped training folds. The command saves the pipeline and its validation summary under `models/` before the separate scoring command reads the holdout. Linear Regression kept its intercept.

| Tree | Grouped CV mean MAE (ILS) | Grouped CV SD (ILS) | Original holdout MAE (ILS) |
| --- | ---: | ---: | ---: |
| Original depth-12 tree | 14,260.36 | 481.72 | 15,807.02 |
| Selected tree | 13,279.26 | 439.05 | 14,769.69 |

The selected tree was scored on the same 1,748-listing holdout used in PAL-13. The later sensitivity check on 1,747 listings gave 14,696.32 ILS after setting aside the documented installment ad. Both scores use the same fitted tree.

## Compare the saved models on the original holdout

With the three PAL-13 model files and the private split CSV in place, run:

```powershell
python -m src.evaluation.student_model_report reports/pal13-local
```

Choose a new local output folder. The command evaluates the same 1,748 listings for all three saved models and writes aggregate scores and a chart.

| Model | MAE (ILS) | RMSE (ILS) | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 16,738.01 | 28,414.79 | 0.7121 |
| Original Decision Tree | 15,807.02 | 28,907.49 | 0.7020 |
| Selected Decision Tree | 14,769.69 | 28,550.90 | 0.7093 |

The selected tree has the lowest MAE. Linear Regression has a slightly lower RMSE, which gives more weight to large misses. In the highest price group, the selected tree averaged about 38,700 ILS in absolute error, compared with about 11,000 ILS in the lowest group. The chart shows group medians to keep individual listing prices private.

## Price review follow-up

We reran Linear Regression and both Decision Trees after the [PAL-5 price review](https://github.com/Yahya-Zyoud/Palestine-Car-Price-Prediction/pull/25). Each validation fold checked for price outliers using only its fitting rows. The final fits used 4,068 training listings after setting aside 12 severe outliers. Both runs scored all 1,748 listings in the original holdout with the same model settings.

| Model | Grouped CV before | Grouped CV after | Original test before | Original test after |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 13,557.13 | 13,460.48 | 16,738.01 | 16,290.41 |
| Original depth-12 tree | 14,260.36 | 14,260.72 | 15,807.02 | 15,796.01 |
| Selected tree | 13,279.26 | 13,091.50 | 14,769.69 | 14,480.27 |

All scores are MAE in ILS. The review reduced test MAE by about 448 ILS for Linear Regression and 289 ILS for the selected tree. The depth-12 tree changed little. Run the PAL-5 review with `--compare-models` to reproduce the comparison using the approved private inputs. The results JSON also includes the smaller reviewed-test cohorts.
