import csv
import os
import uuid
from datetime import datetime

# Logging for the AAVAIL revenue forecasting API.
# The course requires log files to carry (at a minimum) the runtime,
# timestamp, prediction, input summary and model version.
# Prediction logs are written to one file per month, training logs
# to a single file. When test=True the entries go to a "test"
# sub-directory so unit tests never touch the production logs.

DEFAULT_LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

PREDICT_HEADER = ["unique_id", "timestamp", "country", "target_date",
                  "y_pred", "y_proba", "model_version", "runtime"]
TRAIN_HEADER = ["unique_id", "timestamp", "tag", "date_range", "rmse",
                "runtime", "model_version", "model_version_note"]


def _resolve_log_dir(log_dir=None):
    if log_dir:
        return log_dir
    return os.environ.get("AAVAIL_LOG_DIR", DEFAULT_LOG_DIR)


def _log_path(name, header, log_dir=None, test=False):
    directory = _resolve_log_dir(log_dir)
    if test:
        directory = os.path.join(directory, "test")
    if not os.path.isdir(directory):
        os.makedirs(directory)
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)
    return path


def _append(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def update_train_log(tag, date_range, metrics, runtime, model_version,
                     model_version_note, test=False, log_dir=None):
    path = _log_path("aavail-train-revenue.log", TRAIN_HEADER,
                     log_dir=log_dir, test=test)
    if isinstance(metrics, dict):
        rmse = metrics.get("rmse")
    else:
        rmse = metrics
    row = [str(uuid.uuid4()), datetime.utcnow().isoformat(), tag,
           "%s - %s" % (date_range[0], date_range[1]), rmse, runtime,
           model_version, model_version_note]
    _append(path, row)
    return path


def update_predict_log(country, y_pred, y_proba, target_date, runtime,
                       model_version, test=False, log_dir=None):
    now = datetime.utcnow()
    name = "aavail-predict-revenue-%s-%s.log" % (now.year, str(now.month).zfill(2))
    path = _log_path(name, PREDICT_HEADER, log_dir=log_dir, test=test)
    row = [str(uuid.uuid4()), now.isoformat(), country, str(target_date),
           y_pred, y_proba, model_version, runtime]
    _append(path, row)
    return path


def read_predict_log(log_dir=None, test=False):
    import glob
    directory = _resolve_log_dir(log_dir)
    if test:
        directory = os.path.join(directory, "test")
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "aavail-predict-revenue-*.log"))):
        with open(path, newline="") as f:
            rows.extend(list(csv.DictReader(f)))
    return rows


def read_train_log(log_dir=None, test=False):
    directory = _resolve_log_dir(log_dir)
    if test:
        directory = os.path.join(directory, "test")
    path = os.path.join(directory, "aavail-train-revenue.log")
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
