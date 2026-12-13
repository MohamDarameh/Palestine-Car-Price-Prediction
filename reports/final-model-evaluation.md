# Model comparison (PAL-20)

Tuned SVR had the lowest grouped validation MAE (10,286.46 ILS) across the five regressors. Its original holdout MAE was 12,020.06 ILS, 948.60 ILS lower than tuned XGBoost.

| Model | Grouped CV MAE (ILS) | Original test MAE (ILS), n=1,748 | Test MAE after review (ILS), n=1,747 |
| --- | ---: | ---: | ---: |
| Training-median baseline | 31,862.48 | 35,646.02 | 35,635.26 |
| Tuned Random Forest | 11,734.15 | 13,674.02 | 13,601.89 |
| Tuned SVR | 10,286.46 | 12,020.06 | 11,947.68 |
| Tuned XGBoost | 11,393.33 | 12,968.66 | 12,899.38 |
| Linear Regression | 13,557.13 | 16,738.01 | 16,665.29 |
| Decision Tree | 14,260.36 | 15,807.02 | 15,744.26 |

We selected SVR for the app using grouped validation MAE. Its mean error was 1,106.87 ILS lower than [tuned XGBoost](xgboost-evaluation.md), the runner-up. Random Forest, SVR and XGBoost used the same folds for tuning, so their validation scores may be optimistic.

## Evaluation method

The baseline and all five regressors used the same five shuffled vehicle-group folds (seed 42) over 4,080 training listings. Listings with the same recorded vehicle-group ID stayed together. The CV column is the unweighted mean of the five validation MAEs. For the tuned models, these are the folds used to select hyperparameters.

The primary evaluation uses all 1,748 original holdout listings. The reviewed column is a sensitivity check on 1,747 listings. After reviewing test errors, the team excluded one installment advertisement because its full cash asking price could not be verified. The exclusion applied only to test scoring. The training folds and fitted models were unchanged.

Run `python -m src.evaluation.score_holdout` from the repository root for the baseline, Random Forest and SVR. Repeat with `--model` and each filename in turn for the other pipelines (`tuned_xgboost.joblib`, `real_training_only_linear_regression.joblib`, `real_training_only_decision_tree.joblib`). See [linear and tree training](../docs/linear-and-tree.md). The [README](../README.md#reproduce-the-reported-test-results) lists the required files.

## Grouped validation results (PAL-16)

The six model columns report validation MAE in ILS. Each fit used the other four folds, including for preprocessing and SVR target scaling.

| Fold | Listings | Median | Random Forest | SVR | XGBoost | Linear Regression | Decision Tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 808 | 30,893.90 | 11,762.38 | 10,908.40 | 12,602.61 | 14,564.29 | 14,602.63 |
| 2 | 816 | 33,123.99 | 11,147.80 | 9,403.91 | 11,031.83 | 13,084.58 | 14,025.35 |
| 3 | 831 | 31,423.34 | 11,850.12 | 10,183.42 | 11,145.00 | 12,976.86 | 13,750.56 |
| 4 | 810 | 32,573.31 | 12,457.72 | 11,141.66 | 11,667.15 | 14,169.59 | 15,030.38 |
| 5 | 815 | 31,297.85 | 11,452.71 | 9,794.91 | 10,520.08 | 12,990.32 | 13,892.86 |
| Fold SD | | 842.20 | 438.36 | 655.64 | 706.01 | 673.91 | 481.72 |

Fold SD is the population standard deviation of the five fold MAEs in ILS. The baseline, Random Forest and SVR use published fold scores rounded to two decimals.

## Hyperparameter search (PAL-17)

Linear Regression used ordinary least squares with an intercept. Decision Tree used fixed settings (absolute error, depth 12, minimum leaf size 5, seed 42). Neither was tuned. XGBoost compared 25 candidates and selected 500 trees, depth 7, learning rate 0.1 and minimum child weight 1. See the [XGBoost search](xgboost-evaluation.md) for the full grid.

GridSearchCV evaluated every combination on the same five folds using negative mean absolute error. It selected the lowest mean validation MAE and refit the winning pipeline on all 4,080 training listings. The baseline predicted the training median in each fold and had no tuning parameters.

| Model | Candidate settings | Selected settings |
| --- | --- | --- |
| Random Forest | 12 combinations of `max_features` (1.0, 0.5), `min_samples_leaf` (1, 2, 4), and `max_depth` (None, 20). Fixed at 100 trees and seed 42. | `max_features=0.5`, `min_samples_leaf=1`, `max_depth=None` |
| SVR | 18 combinations of `C` (1, 4, 16), `epsilon` (0.03, 0.1), and `gamma` (scale, 0.08, 0.5). All used the RBF kernel and standardized training prices. | `C=16`, `epsilon=0.1`, `gamma=0.08` |

## Random Forest feature importance (PAL-21)

For each grouped fold, we refit the tuned pipeline on the other four folds. On the validation listings, we shuffled one input at a time and measured the increase over the original MAE. Each fold result averages 10 permutations using NumPy's default random generator, restarted at seed 42 for each input and fold. The table gives the unweighted mean and sample standard deviation across the five fold results, in ILS.

| Input | Mean increase in MAE | Standard deviation across folds |
| --- | ---: | ---: |
| Model year | 20,811.24 | 766.54 |
| Make | 9,126.81 | 706.88 |
| Model | 4,961.21 | 447.82 |
| Fuel type | 4,832.47 | 466.00 |

Model year ranked first and make second on every fold. Model and fuel type switched order on fold 4. Shuffling make or model independently can produce make–model combinations absent from the listings, so those scores reflect how the fitted forest handles disrupted combinations.

## SVR feature importance and comparison (PAL-21)

The tuned SVR used the same five grouped training folds and the same 10 permutations per input as the Random Forest. Before shuffling, all five SVR validation MAEs matched the PAL-16 results to the cent.

| Input | SVR mean increase in MAE (ILS) | SVR standard deviation across folds (ILS) | Random Forest mean increase in MAE (ILS) |
| --- | ---: | ---: | ---: |
| Model year | 20,243.27 | 1,255.80 | 20,811.24 |
| Make | 15,579.72 | 1,305.47 | 9,126.81 |
| Model | 12,386.54 | 1,099.89 | 4,961.21 |
| Fuel type | 2,523.56 | 428.15 | 4,832.47 |

Model year ranked first for both models on every fold. The SVR ranked make second, model third, and fuel type fourth on every fold. Shuffling model increased SVR error by about 2.5 times the increase observed for the forest. These increases measure each fitted model's reliance on an input when predicting asking prices.
