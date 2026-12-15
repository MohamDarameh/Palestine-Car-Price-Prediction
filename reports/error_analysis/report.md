# Where the tuned SVR misses used-car asking prices

**Original holdout · 1,748 listings · ILS**
The SVR was within 20% on 70.9% of listings. Its median absolute error was 6,774 ILS, but the largest 88 misses contributed 31.6% of total absolute error. Training coverage is the most useful warning signal available before seeing the asking price.

## Coverage at prediction time

| Training evidence | Listings | MAE | Mean signed error | Within 20% | Largest misses |
|---|---:|---:|---:|---:|---:|
| Same make, model, year and fuel | 1,243 | 8,454 | +2,189 | 76.7% | 19 |
| Known pair, new year or fuel combination | 402 | 16,968 | +3,755 | 62.9% | 38 |
| New make-model pair | 103 | 35,743 | +958 | 32.0% | 31 |

Small average bias for new pairs hides large errors in both directions. MAE fell from 20,385 for pairs with 1–2 training listings to 8,193 with 26 or more. Exact-match counts showed less improvement beyond 3–5 examples (7,775 versus 7,632 with 26+). Vehicle mix could explain part of these differences. The encoder ignores unknown categories, and even familiar individual categories can form a new pair.

## Direction by actual asking price

| ILS | Listings | MAE | Mean signed error | Within 20% |
|---|---:|---:|---:|---:|
| Below 50,000 | 713 | 7,932 | +5,252 | 61.0% |
| 50,000 to below 100,000 | 677 | 10,201 | +4,241 | 78.7% |
| 100,000 to below 150,000 | 220 | 17,758 | +1,671 | 74.1% |
| 150,000 through 200,000 | 87 | 20,517 | −4,712 | 85.1% |
| Above 200,000 | 51 | 54,068 | −43,994 | 66.7% |

The SVR overestimated 68.4% of the lowest band and underestimated about 71% of the highest. The highest band contributed 22 of the 88 largest misses. Grouping by actual price can itself produce this pattern because the outcome also enters the residual. Actual price is unavailable at prediction time. Check calibration by predicted price on out-of-fold training predictions before considering any adjustment.

## Other patterns

- BMW (66) had MAE 29,166 and bias −11,218. Hyundai (355) had MAE 7,052 and bias +3,782. Hyundai Tucson (105) averaged +4,631 with 71.4% overestimated, while Skoda Octavia (128) averaged −295 despite MAE 8,780.
- Pre-2010 cars (265) had lower MAE than 2020–24 cars (408), 7,784 versus 15,503, yet fewer predictions within 20%, 54.3% versus 79.2%. A fixed currency miss matters more at lower prices. The 2025+ group (34) warrants more observations given MAE 39,039.
- Hybrids (130) averaged +9,156 with 83.8% within tolerance. Petrol (871) averaged +1,320 with 68.3% within tolerance. Only nine electric listings prevent a reliable comparison.
- Cars4Sale.ps (550) showed more frequent overestimation than previous_local (1,198), 74.0% versus 54.3%, and higher bias (+5,852 versus +928). Compare similar cars and listing periods across sources before attributing this gap to source quality.

## Model comparison and next steps

Overall MAE was 12,020.06 for SVR, 12,968.66 for XGBoost, 13,674.02 for Random Forest, 16,738.01 for Linear Regression and 35,646.02 for the training median. The reproduced tuned Decision Tree scored 14,769.69 ILS. Random Forest had slightly lower MAE on unseen pairs (34,145) and XGBoost above 200,000 (50,983). These exploratory differences do not establish a better routing rule.

1. Show comparable counts and warn users when a pair is absent. Estimate uncertainty from training folds grouped by make-model and validate on fresh data.
2. Prioritize collecting underrepresented configurations. Audit the 19 large misses with exact matches privately for inconsistent prices or omitted differences such as trim, mileage and condition. These are hypotheses. The four inputs cannot distinguish such cases.
3. Keep the frozen model and holdout unchanged. Test any new features or calibration using training folds and reserve a new sample for confirmation.

## Reproduction and interpretation

Run `python -m src.evaluation.error_analysis` with the trusted artifacts and frozen data. The extended evaluator checks artifact provenance and reference MAEs. Only original predictions enter [groups.csv](groups.csv). The reviewed sensitivity cohort stays separate. No retraining, tuning or exclusions were applied.

[svr_tail.csv](svr_tail.csv) uses the same 88 listings for every predictor, selected by SVR absolute error at or above its 95th percentile (about 40,380 ILS). Their SVR MAE was 75,442. Selection favors competitors in this subset. Dimensions overlap and should never be summed together.

Counts use only 4,080 manifest training listings after pipeline alias normalization. Pair counts ignore year and fuel. Positive bias means predicted minus actual is positive. Percentage metrics use positive targets only. Groups below five show counts only, and groups of 5–29 are flagged small. These are reporting conventions. Larger groups remain descriptive, especially across many comparisons.
