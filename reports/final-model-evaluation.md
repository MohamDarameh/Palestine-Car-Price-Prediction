# Final model evaluation

## Model comparison (PAL-20)

Tuned SVR had the lowest grouped validation mean absolute error (MAE) among the four models reported so far. It also had the lowest MAE among the three models evaluated on both test cohorts. It scored 12,020.06 ILS on the original 1,748 listings and 11,947.68 ILS on the 1,747 listings retained after test-error review.

| Model | Grouped CV MAE (ILS) | Original test MAE (ILS), n=1,748 | Test MAE after review (ILS), n=1,747 |
| --- | ---: | ---: | ---: |
| Training-median baseline | 31,862.48 | 35,646.02 | 35,635.26 |
| Tuned Random Forest | 11,734.15 | 13,674.02 | 13,601.89 |
| Tuned SVR | 10,286.46 | 12,020.06 | 11,947.68 |
| XGBoost (fixed parameters) | 11,572.79 | Not evaluated | Not evaluated |
| Linear Regression (Deaa) | Pending | Pending | Pending |
| Decision Tree (Deaa) | Pending | Pending | Pending |

[Mohammad's PAL-15 results](https://github.com/Yahya-Zyoud/Palestine-Car-Price-Prediction/blob/61aeb9933c63f3d1b11b814d52cf24cb4c4d5d50/docs/xgboost.md) cover grouped validation only. XGBoost used fixed parameters throughout, while Random Forest and SVR used these folds for tuning.

## Evaluation method

All four models with validation scores used the same five shuffled vehicle-group folds (seed 42) over 4,080 training listings. Listings with the same recorded vehicle-group ID stayed together. The CV column is the unweighted mean of the five validation MAEs. For the tuned models, these are the folds used to select hyperparameters.

Both test columns use the saved models fitted on all 4,080 training listings, and all three tested models use the same listings within each column. After reviewing test errors, the team excluded one installment advertisement because its full cash asking price could not be verified. The reviewed result is a sensitivity check for that exclusion. The ranking was the same in both test cohorts.

Run `python -m src.evaluation.score_holdout` from the repository root to reproduce the two test columns from the saved models. The [README](../README.md#reproduce-the-reported-test-results) lists the required files.

## Grouped validation results (PAL-16 and PAL-15)

Each cell reports validation MAE in ILS. Each fit used the other four folds, including for preprocessing and SVR target scaling.

| Fold | Validation listings | Median baseline | Tuned Random Forest | Tuned SVR | XGBoost (fixed parameters) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 808 | 30,893.90 | 11,762.38 | 10,908.40 | 12,595.49 |
| 2 | 816 | 33,123.99 | 11,147.80 | 9,403.91 | 11,068.72 |
| 3 | 831 | 31,423.34 | 11,850.12 | 10,183.42 | 11,391.86 |
| 4 | 810 | 32,573.31 | 12,457.72 | 11,141.66 | 12,138.78 |
| 5 | 815 | 31,297.85 | 11,452.71 | 9,794.91 | 10,669.09 |

## Hyperparameter search (PAL-17)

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
