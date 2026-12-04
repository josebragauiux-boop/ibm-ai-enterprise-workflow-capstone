import os
import sys
import time
from datetime import datetime

from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logger
import model

# Paths are resolved relative to the repository root (the parent of src/).
# model.py stores its models in ./models relative to the working
# directory, so the API always runs from the repository root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("AAVAIL_DATA_DIR", os.path.join(ROOT, "data", "cs-train"))
MODEL_DIR = os.path.join(ROOT, "models")

# Countries with a trained model: all countries combined plus the
# ten countries with the most revenue (see cslib.fetch_ts).
KNOWN_COUNTRIES = ["all", "united_kingdom", "eire", "germany", "france",
                   "netherlands", "norway", "hong_kong", "portugal",
                   "singapore", "spain"]

app = Flask(__name__)


def _parse_date(body):
    if body.get("date"):
        try:
            parsed = datetime.strptime(str(body["date"]), "%Y-%m-%d")
        except ValueError:
            return None, "date must be in YYYY-MM-DD format"
        return parsed, None
    year, month, day = body.get("year"), body.get("month"), body.get("day")
    if year is None or month is None or day is None:
        return None, "a target date is required (year, month and day, or date as YYYY-MM-DD)"
    try:
        parsed = datetime(int(year), int(month), int(day))
    except (ValueError, TypeError):
        return None, "year, month and day must form a valid calendar date"
    return parsed, None


@app.route("/", methods=["GET"])
def index():
    return jsonify({"service": "aavail-revenue-api",
                    "model_version": model.MODEL_VERSION,
                    "endpoints": ["/train", "/predict", "/logfile"],
                    "countries": KNOWN_COUNTRIES})


@app.route("/train", methods=["POST"])
def train():
    body = request.get_json(force=True, silent=True) or {}
    test = bool(body.get("test", False))
    start = time.time()
    try:
        model.model_train(DATA_DIR, test=test)
    except Exception as exc:
        return jsonify({"error": "training failed: %s" % exc}), 500
    runtime = time.time() - start
    saved = sorted(f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")) if os.path.isdir(MODEL_DIR) else []
    return jsonify({"status": "trained", "test": test, "runtime": round(runtime, 1),
                    "model_version": model.MODEL_VERSION, "models": saved})


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}
    country = body.get("country")
    if not country:
        return jsonify({"error": "country is required (for example united_kingdom, or all for all countries combined)"}), 400
    country_key = str(country).strip().lower().replace(" ", "_")
    if country_key not in KNOWN_COUNTRIES:
        return jsonify({"error": "unknown country: %s" % country}), 400
    target, error = _parse_date(body)
    if error:
        return jsonify({"error": error}), 400
    start = time.time()
    try:
        result = model.model_predict(country_key, str(target.year),
                                     str(target.month).zfill(2),
                                     str(target.day).zfill(2))
    except Exception as exc:
        message = str(exc)
        if "not in range" in message:
            return jsonify({"error": message}), 400
        return jsonify({"error": "prediction failed: %s" % exc}), 500
    runtime = time.time() - start
    y_pred = result["y_pred"]
    try:
        y_pred = float(y_pred[0])
    except (TypeError, IndexError):
        y_pred = float(y_pred)
    return jsonify({"country": country_key,
                    "target_date": target.strftime("%Y-%m-%d"),
                    "y_pred": y_pred,
                    "y_proba": result.get("y_proba"),
                    "model_version": model.MODEL_VERSION,
                    "runtime": round(runtime, 3)})


@app.route("/logfile", methods=["GET"])
def logfile():
    try:
        limit = int(request.args.get("limit", 100))
    except ValueError:
        limit = 100
    rows = logger.read_predict_log()
    return jsonify({"count": len(rows), "rows": rows[-limit:]})


if __name__ == "__main__":
    os.chdir(ROOT)
    app.run(host="0.0.0.0", port=5000)
