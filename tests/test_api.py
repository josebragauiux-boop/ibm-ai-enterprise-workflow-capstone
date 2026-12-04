import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ["AAVAIL_DATA_DIR"] = os.path.join(ROOT, "data", "cs-train")

import app as api


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.orig_cwd = os.getcwd()
        cls.orig_log_dir = os.environ.get("AAVAIL_LOG_DIR")
        os.environ["AAVAIL_LOG_DIR"] = os.path.join(cls.tmp, "logs")
        os.chdir(ROOT)
        cls.client = api.app.test_client()

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.orig_cwd)
        if cls.orig_log_dir is None:
            os.environ.pop("AAVAIL_LOG_DIR", None)
        else:
            os.environ["AAVAIL_LOG_DIR"] = cls.orig_log_dir
        shutil.rmtree(cls.tmp)

    def test_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertEqual(body["service"], "aavail-revenue-api")
        self.assertIn("predict", str(body["endpoints"]))

    def test_predict_missing_country(self):
        resp = self.client.post("/predict", json={"date": "2018-01-05"})
        self.assertEqual(resp.status_code, 400)

    def test_predict_unknown_country(self):
        resp = self.client.post("/predict", json={"country": "atlantis", "date": "2018-01-05"})
        self.assertEqual(resp.status_code, 400)

    def test_predict_bad_date(self):
        resp = self.client.post("/predict", json={"country": "all", "date": "not-a-date"})
        self.assertEqual(resp.status_code, 400)

    def test_predict_date_out_of_range(self):
        resp = self.client.post("/predict", json={"country": "all", "date": "2025-01-05"})
        self.assertEqual(resp.status_code, 400)

    def test_predict_all_countries(self):
        resp = self.client.post("/predict", json={"country": "all", "date": "2018-01-05"})
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertIsInstance(body["y_pred"], float)
        self.assertGreater(body["y_pred"], 0)

    def test_predict_specific_country(self):
        resp = self.client.post("/predict", json={"country": "united_kingdom", "year": 2018, "month": 1, "day": 5})
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertEqual(body["country"], "united_kingdom")
        self.assertGreater(body["y_pred"], 0)

    def test_logfile_returns_prediction_rows(self):
        self.client.post("/predict", json={"country": "all", "date": "2018-01-05"})
        resp = self.client.get("/logfile")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertGreaterEqual(body["count"], 1)


class TestTrainEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.orig_cwd = os.getcwd()
        cls.orig_log_dir = os.environ.get("AAVAIL_LOG_DIR")
        os.environ["AAVAIL_LOG_DIR"] = os.path.join(cls.tmp, "logs")
        os.chdir(cls.tmp)
        cls.client = api.app.test_client()

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.orig_cwd)
        if cls.orig_log_dir is None:
            os.environ.pop("AAVAIL_LOG_DIR", None)
        else:
            os.environ["AAVAIL_LOG_DIR"] = cls.orig_log_dir
        shutil.rmtree(cls.tmp)

    def test_train_test_mode_writes_models_to_working_dir(self):
        resp = self.client.post("/train", json={"test": True})
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertEqual(body["status"], "trained")
        saved = os.listdir(os.path.join(self.tmp, "models"))
        self.assertTrue(any(f.startswith("test-all-") for f in saved))
        self.assertTrue(any(f.startswith("test-united_kingdom-") for f in saved))


if __name__ == "__main__":
    unittest.main()
