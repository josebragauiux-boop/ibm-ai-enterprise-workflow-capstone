# AAVAIL Revenue Forecasting — AI Workflow Capstone

Capstone project for the IBM AI Enterprise Workflow specialization (Course 6, AI in Production). The project forecasts the total revenue of the AAVAIL streaming service over the next 30 days, for all countries combined and for each of the ten highest-revenue countries, and serves the forecast through a containerized API with unit tests, logging and performance monitoring.

## The three parts

- **Part 1 — Data investigation** (`notebooks/01-eda.ipynb`, `reports/part1-deliverable.html`): hypotheses, EDA and findings for business stakeholders. Total revenue 3,914,197; the United Kingdom dominates with 3,521,514 (90.0%). Activity peaks in November–December. `customer_id` is missing in 23.3% of the rows and cannot be used as a feature.
- **Part 2 — Model iteration** (`notebooks/02-modeling.ipynb`, `reports/part2-model-report.md`): comparison of mean / previous-year baselines, Ridge, Random Forest and Gradient Boosting. Random Forest wins (hold-out RMSE 16,522.0 for all countries; 16,158.6 after `GridSearchCV` tuning) and is re-trained on all data.
- **Part 3 — Model production** (`reports/part3-final-report.md`): Flask API with `/train`, `/predict` and `/logfile` endpoints, Docker image, 20 unit tests (all passing) and post-production monitoring. On the Aug–Dec 2019 hold-out the model underestimates revenue (bias -49,932.6 on the combined series) — the monitoring caught the degradation and a re-train is recommended.

## Data

Monthly JSON files (Nov 2017 – Jul 2019) from `https://github.com/aavail/ai-workflow-capstone`: 815,011 records, 495 unique invoice dates, 38 countries. Revenue per line is the `price` column (`total_price` renamed to `price`, as in the solution-guidance `cslib.py`); both fields are per-line totals, so revenue is not multiplied by `times_viewed`. Run `src/ingest.py` (or the `/train` endpoint) to download the data; `data/` is not committed.

## Quickstart

```bash
docker build -t aavail-capstone .
docker run -p 5000:5000 aavail-capstone
curl -X POST http://localhost:5000/predict -H 'Content-Type: application/json' -d '{"country": "united_kingdom", "year": 2019, "month": 7, "day": 15}'
```

Without Docker: `pip install -r requirements.txt`, then `python src/app.py` (needs `PYTHONPATH=src`). Retrain with `curl -X POST http://localhost:5000/train -H 'Content-Type: application/json' -d '{"test": false}'`. Run the tests with `python run-tests.py` (about 10 minutes: the API tests reload the production models on every prediction).

## Results (verified)

- EDA: 815,011 records; UK revenue 3,521,514 (90.0% of 3,914,197); daily revenue mean 7,907.5; November peak activity (141.5 purchases/day).
- Modeling: Random Forest hold-out RMSE 16,522.0 untuned / 16,158.6 tuned (all countries); 18,396.0 / 18,388.8 (United Kingdom).
- Production: 11 models (`sl-{country}-0_1.joblib`, version 0.1); 20/20 unit tests passing; post-production RMSE 74,648.5 with bias -49,932.6 on the combined series.
