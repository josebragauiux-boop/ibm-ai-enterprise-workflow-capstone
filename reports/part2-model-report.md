# Capstone Part 2 — Model Iteration: forecasting AAVAIL revenue

**Audience:** fellow members of the data science team.
**Date:** 2026-12-04. Full comparison: `notebooks/02-modeling.ipynb`.

## Goal

Predict the total revenue over the next 30 days, for all countries combined and for each of the ten highest-revenue countries (United Kingdom, EIRE, Germany, France, Netherlands, Norway, Hong Kong, Portugal, Singapore, Spain). The forecast feeds a revenue-projection tool for managers and executives.

## Data

- Source: `https://github.com/aavail/ai-workflow-capstone` (`cs-train`), 21 monthly JSON files, November 2017 – July 2019.
- 815,011 records, 495 unique invoice dates, spanning 610 calendar days (28 Nov 2017 – 31 Jul 2019), 38 countries.
- Revenue per line is the `price` column (`total_price` renamed to `price`, as in the solution-guidance `cslib.py`): both fields are per-line totals (mean `price` 4.62, mean `total_price` 5.56), so revenue is **not** multiplied by `times_viewed`. Total revenue: 3,914,197; United Kingdom: 3,521,514 (90.0% of the total) — this matches the course quiz's official figure.
- `customer_id` is missing in 189,762 rows (23.3%); there are 5,225 unique customers, 4,493 unique streams and 42,646 unique invoices. `customer_id` cannot be used as a feature — it is the hardest feature to include when the data are formatted as time series.
- Daily revenue can be negative (returns/cancellations): mean 7,907.5, SD 10,972.6, median 5,971.4, min -44,990.0, max 170,304.2.
- Seasonality: November is the peak month for activity (141.5 purchases/day, 16,114.4 views/day); December has the highest daily revenue (14,920.2), followed by November (12,976.7). See `notebooks/01-eda.ipynb` and `reports/part1-deliverable.html`.

## Features

`cslib.engineer_features` builds daily time series (`convert_to_ts`) and then 7 features per row: `previous_7`, `previous_14`, `previous_28`, `previous_70`, `previous_year`, `recent_invoices`, `recent_views`. The target is the revenue over the next 30 days. Each series has 549 rows. No feature is derived from `customer_id`.

## Approaches compared

Same split for every model: 75/25 shuffled split, `random_state=42`; hold-out RMSE.

| model | all countries | United Kingdom |
|---|---:|---:|
| mean baseline | 81,155.7 | 79,705.8 |
| previous-year baseline | 160,438.4 | 144,845.6 |
| Ridge regression | 55,558.9 | 52,975.2 |
| Random Forest | 16,522.0 | 18,396.0 |
| Gradient Boosting | 21,301.5 | 26,572.2 |

- Random Forest wins by a wide margin on both series.
- The previous-year baseline is worse than the mean baseline: revenue grows year over year, so last year's value is a bad predictor of the next 30 days.
- Tuning the Random Forest with `GridSearchCV` (5-fold, `Pipeline(StandardScaler + RandomForestRegressor)`) improves the hold-out RMSE further to 16,158.6 (all countries) and 18,388.8 (United Kingdom).

## Decision

Ship the tuned Random Forest. The production training (`model.model_train`, `test=False`) re-trains on **all** available data and saves 11 models (`models/sl-{country}-0_1.joblib`, `MODEL_VERSION 0.1`): `all` plus the ten countries above.

## Figures

- `reports/figures/model-comparison-rmse.png`
- `reports/figures/rf-actual-vs-predicted.png`
- `reports/figures/rf-feature-importances.png`

## Limitations and next steps

- `customer_id` is unusable (23.3% missing); no per-customer features.
- Returns make some daily revenues negative; the model is a lag-based forecaster with no exogenous features (no promotions, no price changes).
- Production behaviour is monitored in Part 3: the model underestimates revenue on the Aug–Dec 2019 hold-out, so a re-train cadence is recommended.
