"""线上已确认的默认文件不得被另一版预测悄悄替换。"""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from submission import make_submission as submission


class SubmissionTest(unittest.TestCase):
    def test_published_csv_matches_scored_archive(self):
        path = ROOT / "submission" / "tc_comp_predict_table.csv"
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        backtest = json.loads((ROOT / "reports" / "profile_backtest.json").read_text())
        self.assertEqual(digest, backtest["csv_sha256_lf"]["stage10_online135"])
        self.assertEqual(digest, submission.ARCHIVE_SHA256)

    def test_different_forecast_is_rejected_before_writing(self):
        dates = pd.date_range("2014-06-01", "2014-09-30")
        series = pd.DataFrame({"purchase": 260000000, "redeem": 270000000}, index=dates)
        versions = {name: series.tail(30) for name in
                    ("stage8_online121", "stage9_7925356", "stage10_candidate")}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "tc_comp_predict_table.csv"
            target.write_bytes(b"previous")
            with (patch.object(submission, "SUB_DIR", folder),
                  patch.object(submission._env, "REPORTS", folder),
                  patch.object(submission._env, "FIGS", folder),
                  patch.object(submission, "load_history", return_value=series),
                  patch.object(submission, "forecast_versions", return_value=versions)):
                with self.assertRaisesRegex(ValueError, "matches_online_135"):
                    submission.main()
            self.assertEqual(target.read_bytes(), b"previous")
