import csv
import glob
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import logger


class TestPredictLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_creates_monthly_file_with_header_and_row(self):
        path = logger.update_predict_log("all", 12345.6, None, "2019-07-01", "00:00:01", 0.1, test=True, log_dir=self.tmp)
        self.assertTrue(os.path.isfile(path))
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["country"], "all")
        self.assertEqual(rows[0]["target_date"], "2019-07-01")
        self.assertEqual(rows[0]["y_pred"], "12345.6")
        self.assertEqual(rows[0]["model_version"], "0.1")

    def test_test_mode_is_isolated_from_production_logs(self):
        logger.update_predict_log("all", 1.0, None, "2019-07-01", "00:00:01", 0.1, test=True, log_dir=self.tmp)
        prod_files = glob.glob(os.path.join(self.tmp, "aavail-predict-revenue-*.log"))
        self.assertEqual(prod_files, [])
        test_files = glob.glob(os.path.join(self.tmp, "test", "aavail-predict-revenue-*.log"))
        self.assertEqual(len(test_files), 1)

    def test_read_predict_log_returns_rows(self):
        logger.update_predict_log("united_kingdom", 999.0, None, "2019-06-15", "00:00:01", 0.1, test=True, log_dir=self.tmp)
        rows = logger.read_predict_log(log_dir=self.tmp, test=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["country"], "united_kingdom")


class TestTrainLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_records_rmse_and_date_range(self):
        path = logger.update_train_log("all", ("2017-11-28", "2019-07-31"), {"rmse": 16158.6}, "00:01:00", 0.1, "note", test=True, log_dir=self.tmp)
        self.assertTrue(os.path.isfile(path))
        rows = logger.read_train_log(log_dir=self.tmp, test=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tag"], "all")
        self.assertEqual(rows[0]["rmse"], "16158.6")
        self.assertEqual(rows[0]["date_range"], "2017-11-28 - 2019-07-31")

    def test_read_train_log_empty_when_missing(self):
        self.assertEqual(logger.read_train_log(log_dir=self.tmp, test=True), [])


if __name__ == "__main__":
    unittest.main()
