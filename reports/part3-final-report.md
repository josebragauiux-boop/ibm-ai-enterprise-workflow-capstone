# Capstone Part 3 — Model Production: API, Docker, tests and monitoring

**Audience:** data science team and engineering.
**Date:** 2026-12-04.

## What was built

- **Flask API** (`src/app.py`, runs on `0.0.0.0:5000`):
  - `GET /` — health check.
  - `POST /train` — retrains all 11 models (`{"test": false}` for production models, `true` for test models).
  - `POST /predict` — `{"country": "united_kingdom", "year": 2019, "month": 7, "day": 15}` returns `y_pred` (revenue over the next 30 days). An unknown country or a target date outside the trained range returns HTTP 400.
  - `GET /logfile?limit=N` — returns the recent prediction log.
- **Data ingestion** (`src/ingest.py`): `download_data` clones `https://github.com/aavail/ai-workflow-capstone` (tarball fallback), `load_raw` reads the JSONs, `build_time_series` builds the daily series. Ingestion is a function/script so it can be automated.
- **Logging** (`src/logger.py`): monthly prediction logs `aavail-predict-revenue-{yyyy}-{mm}.log` (unique_id, timestamp, country, target_date, y_pred, y_proba, model_version, runtime) and `aavail-train-revenue.log`. `test=True` writes under `test/` so tests never touch production logs. Log directory configurable via `AAVAIL_LOG_DIR`.
- **Docker** (`Dockerfile`): `python:3.7-slim`, `WORKDIR /app`, `PYTHONPATH=/app/src`, `EXPOSE 5000`, `CMD ["python", "src/app.py"]`.
- **Unit tests** (`tests/`, `run-tests.py`): 20 tests, all passing — logger (5), model (6), API (9), including train-in-test-mode and predict for a specific country, for all countries and for an unknown country. Run with `python run-tests.py`. Note: the suite takes about 10 minutes because the API tests reload the production models on every prediction.

## Post-production analysis

`src/monitor.py` joins the training series with the production hold-out (`cs-production`, Aug–Dec 2019), predicts with the trained models and compares with the actuals. Full output: `reports/post-production-analysis.md`. 92 target dates evaluated.

| series | RMSE | mean actual | mean predicted | bias |
|---|---:|---:|---:|---:|
| all | 74,648.5 | 231,266.3 | 181,333.7 | -49,932.6 |
| united_kingdom | 52,785.9 | 201,164.3 | 186,563.5 | -14,600.8 |

Drift (as computed by `monitor.py`): mean daily revenue in training 6,131.7 (SD 10,386.5) vs production 7,665.4 (SD 6,017.9); KL divergence 0.2032.

## Interpretation

Revenue kept growing after July 2019 and the Christmas peak arrived, so a model trained only through July 2019 underestimates production revenue — by about 50k per 30-day window on the combined series. The monitoring caught the degradation: the feedback loop works. Recommendation: re-train on the new data (nightly/weekly cadence), re-evaluate, and consider seasonal features. The API, tests and logging already support this loop.

## How to run

```bash
docker build -t aavail-capstone .
docker run -p 5000:5000 aavail-capstone
curl -X POST http://localhost:5000/predict -H 'Content-Type: application/json' -d '{"country": "united_kingdom", "year": 2019, "month": 7, "day": 15}'
curl -X POST http://localhost:5000/train -H 'Content-Type: application/json' -d '{"test": false}'
python run-tests.py
```

## Repository map

```
src/        cslib.py, model.py (solution guidance, patched paths), logger.py, ingest.py, app.py, monitor.py
tests/      test_logger.py, test_model.py, test_api.py
run-tests.py
notebooks/  01-eda.ipynb (Part 1), 02-modeling.ipynb (Part 2)
reports/    part1-deliverable.html, part2-model-report.md, part3-final-report.md, post-production-analysis.md, figures/
data/       downloaded by ingest.py (not committed)
models/     trained by /train (not committed)
logs/       created at runtime (not committed)
```
