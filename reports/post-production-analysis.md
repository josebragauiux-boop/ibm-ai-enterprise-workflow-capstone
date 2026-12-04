# Post-production analysis

Production hold-out: Aug 2019 - Dec 2019 (cs-production).
The table compares the deployed model predictions with the
realised next-30-days revenue (the gold standard).

| country | n | RMSE | mean actual | mean predicted | bias |
|---|---|---|---|---|---|
| all | 92 | 74648.5 | 231266.3 | 181333.7 | -49932.6 |
| united_kingdom | 92 | 52785.9 | 201164.3 | 186563.5 | -14600.8 |

## Drift check (daily revenue, all countries)

- training mean: 6131.7 (std 10386.5)
- production mean: 7665.4 (std 6017.9)
- KL divergence (train vs production): 0.2032

A small KL divergence and a production RMSE close to the
hold-out RMSE mean the model is still valid in production.
