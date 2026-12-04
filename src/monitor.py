import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cslib
import model

# Post-production analysis for the AAVAIL revenue forecasting API.
# It joins the training data (Nov 2017 - Jul 2019) with the production
# hold-out (Aug 2019 - Dec 2019), re-computes the model features, and
# compares the predictions of the deployed models with the realised
# (gold standard) revenue of the next 30 days. It also checks for
# drift by comparing the distribution of daily revenue in production
# with the distribution seen during training.

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "data", "cs-train")
PROD_DIR = os.path.join(ROOT, "data", "cs-production")
START = "2019-08-01"
END = "2019-12-01"


def combined_time_series(train_dir=TRAIN_DIR, prod_dir=PROD_DIR):
    train_ts = cslib.fetch_ts(train_dir)
    prod_ts = cslib.fetch_ts(prod_dir)
    combined = {}
    for key in train_ts:
        if key in prod_ts:
            frame = pd.concat([train_ts[key], prod_ts[key]])
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.sort_values("date").reset_index(drop=True)
            combined[key] = frame
    return combined


def evaluate(country, combined, all_models, start=START, end=END):
    frame = combined[country]
    X, y, dates = cslib.engineer_features(frame, training=True)
    dates = pd.to_datetime(dates)
    mask = (dates >= start) & (dates <= end)
    X_sel, y_sel = X[mask], np.asarray(y)[mask]
    y_pred = all_models[country].predict(X_sel)
    rmse = float(np.sqrt(np.mean((y_sel - y_pred) ** 2)))
    return {"country": country, "n": int(mask.sum()),
            "rmse": round(rmse, 1),
            "mean_actual": round(float(np.mean(y_sel)), 1),
            "mean_pred": round(float(np.mean(y_pred)), 1),
            "bias": round(float(np.mean(y_pred - y_sel)), 1)}


def kl_divergence(a, b, bins=20):
    lo = min(np.min(a), np.min(b))
    hi = max(np.max(a), np.max(b))
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    pa = pa + 1e-9
    pb = pb + 1e-9
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return float(np.sum(pa * np.log(pa / pb)))


def drift_check(combined, country="all"):
    frame = combined[country]
    frame = frame.sort_values("date")
    train_rev = frame[frame["date"] < START]["revenue"].values
    prod_rev = frame[frame["date"] >= START]["revenue"].values
    return {"country": country,
            "train_daily_revenue_mean": round(float(np.mean(train_rev)), 1),
            "prod_daily_revenue_mean": round(float(np.mean(prod_rev)), 1),
            "train_daily_revenue_std": round(float(np.std(train_rev)), 1),
            "prod_daily_revenue_std": round(float(np.std(prod_rev)), 1),
            "kl_divergence_train_vs_prod": round(kl_divergence(train_rev, prod_rev), 4)}


def main():
    os.chdir(ROOT)
    _, all_models = model.model_load()
    print("models loaded:", sorted(all_models.keys()))
    combined = combined_time_series()
    results = {}
    for country in ("all", "united_kingdom"):
        results[country] = evaluate(country, combined, all_models)
        print(country, results[country])
    drift = drift_check(combined, "all")
    print("drift:", drift)
    lines = ["# Post-production analysis", "",
             "Production hold-out: Aug 2019 - Dec 2019 (cs-production).",
             "The table compares the deployed model predictions with the",
             "realised next-30-days revenue (the gold standard).", "",
             "| country | n | RMSE | mean actual | mean predicted | bias |",
             "|---|---|---|---|---|---|"]
    for country, r in results.items():
        lines.append("| %s | %d | %.1f | %.1f | %.1f | %.1f |" % (
            country, r["n"], r["rmse"], r["mean_actual"], r["mean_pred"], r["bias"]))
    lines += ["", "## Drift check (daily revenue, all countries)", "",
              "- training mean: %.1f (std %.1f)" % (drift["train_daily_revenue_mean"], drift["train_daily_revenue_std"]),
              "- production mean: %.1f (std %.1f)" % (drift["prod_daily_revenue_mean"], drift["prod_daily_revenue_std"]),
              "- KL divergence (train vs production): %.4f" % drift["kl_divergence_train_vs_prod"],
              "",
              "A small KL divergence and a production RMSE close to the",
              "hold-out RMSE mean the model is still valid in production."]
    report = os.path.join(ROOT, "reports", "post-production-analysis.md")
    if not os.path.isdir(os.path.dirname(report)):
        os.makedirs(os.path.dirname(report))
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("report written:", report)
    return results, drift


if __name__ == "__main__":
    main()
