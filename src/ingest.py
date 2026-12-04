import os
import shutil
import subprocess
import sys
import tarfile

try:
    from urllib.request import urlretrieve
except ImportError:
    from urllib import urlretrieve

# Data ingestion for the AAVAIL capstone. The raw data live in the
# public AAVAIL repository as monthly JSON invoice files. This module
# downloads them into data/cs-train (Nov 2017 - Jul 2019, the training
# data) and data/cs-production (Aug 2019 - Dec 2019, the production
# hold-out used to test the deployed model) and builds the daily
# time-series features used by the models.

REPO_URL = "https://github.com/aavail/ai-workflow-capstone.git"
TARBALL_URL = "https://github.com/aavail/ai-workflow-capstone/archive/refs/heads/master.tar.gz"


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def download_data(data_dir=None, repo_url=REPO_URL):
    root = _repo_root()
    if data_dir is None:
        data_dir = os.path.join(root, "data")
    if not os.path.isdir(data_dir):
        os.makedirs(data_dir)
    tmp = os.path.join(data_dir, ".tmp-aavail-capstone")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    cloned = False
    try:
        subprocess.check_call(["git", "clone", "--depth", "1", repo_url, tmp])
        cloned = True
    except Exception:
        cloned = False
    if not cloned:
        archive = os.path.join(data_dir, ".tmp-capstone.tar.gz")
        urlretrieve(TARBALL_URL, archive)
        with tarfile.open(archive) as tf:
            tf.extractall(data_dir)
        os.rename(os.path.join(data_dir, "ai-workflow-capstone-master"), tmp)
        os.remove(archive)
    result = {}
    for sub in ("cs-train", "cs-production"):
        src = os.path.join(tmp, sub)
        dst = os.path.join(data_dir, sub)
        if not os.path.isdir(dst):
            os.makedirs(dst)
        for name in os.listdir(src):
            if name.endswith(".json"):
                shutil.copy(os.path.join(src, name), os.path.join(dst, name))
        result["train" if sub == "cs-train" else "production"] = dst
    shutil.rmtree(tmp)
    return result


def load_raw(train_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cslib
    return cslib.fetch_data(train_dir)


def build_time_series(train_dir, clean=False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cslib
    return cslib.fetch_ts(train_dir, clean=clean)


if __name__ == "__main__":
    paths = download_data()
    print("train data:", paths["train"])
    print("production data:", paths["production"])
    ts = build_time_series(paths["train"])
    print("time-series data sets:", sorted(ts.keys()))
    for key in ("all", "united_kingdom"):
        print(key, ts[key].shape, list(ts[key].columns))
