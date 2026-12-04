import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import cslib
import model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "cs-train")


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts = cslib.fetch_ts(DATA_DIR)

    def test_engineer_features_columns_and_shapes(self):
        X, y, dates = cslib.engineer_features(self.ts["all"])
        self.assertEqual(list(X.columns), ["previous_7", "previous_14", "previous_28", "previous_70", "previous_year", "recent_invoices", "recent_views"])
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(dates))

    def test_time_series_has_expected_datasets(self):
        self.assertIn("all", self.ts)
        self.assertIn("united_kingdom", self.ts)
        self.assertEqual(list(self.ts["all"].columns), ["date", "purchases", "unique_invoices", "unique_streams", "total_views", "year_month", "revenue"])


class TestModelPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.orig_cwd = os.getcwd()
        cls.orig_log_dir = os.environ.get("AAVAIL_LOG_DIR")
        os.environ["AAVAIL_LOG_DIR"] = os.path.join(cls.tmp, "logs")
        os.chdir(ROOT)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.orig_cwd)
        if cls.orig_log_dir is None:
            os.environ.pop("AAVAIL_LOG_DIR", None)
        else:
            os.environ["AAVAIL_LOG_DIR"] = cls.orig_log_dir
        shutil.rmtree(cls.tmp)

    def test_models_load(self):
        _, all_models = model.model_load()
        self.assertIn("all", all_models)
        self.assertIn("united_kingdom", all_models)
        self.assertEqual(len(all_models), 11)

    def test_predict_returns_positive_revenue(self):
        result = model.model_predict("all", "2018", "01", "05", test=True)
        self.assertIn("y_pred", result)
        self.assertGreater(float(result["y_pred"][0]), 0)

    def test_predict_unknown_country_raises(self):
        with self.assertRaises(Exception):
            model.model_predict("atlantis", "2018", "01", "05", test=True)

    def test_predict_date_out_of_range_raises(self):
        with self.assertRaises(Exception):
            model.model_predict("all", "2025", "01", "05", test=True)


if __name__ == "__main__":
    unittest.main()
