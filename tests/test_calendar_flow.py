"""月初出整段预测的回归测试，无需赛题数据。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.calendar_flow import forecast
from models.common import platform_metrics


class CalendarForecastTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2013-07-01", "2014-08-31")
        t = np.arange(len(dates))
        self.history = pd.DataFrame({
            "purchase": 2e8 + 4e7 * np.cos(2 * np.pi * t / 7),
            "redeem": 1.9e8 + 6e7 * np.cos(2 * np.pi * t / 7 + .2),
            "mfd_7daily_yield": 5 - t / 1100,
        }, index=dates)
        self.start = pd.Timestamp("2014-08-01")

    def test_only_uses_data_before_issue_date(self):
        past = self.history.loc[self.history.index < self.start]
        expected = forecast(past, self.start)
        corrupted = self.history.copy()
        corrupted.loc[self.start:] = np.nan
        pd.testing.assert_frame_equal(forecast(corrupted, self.start), expected)
        self.assertTrue((expected > 0).all().all())
        self.assertTrue(expected.index.equals(pd.date_range(self.start, periods=30)))

    def test_31_day_diagnostic_matches_submission_horizon(self):
        short = forecast(self.history, self.start, 30)
        long = forecast(self.history, self.start, 31)
        np.testing.assert_allclose(long.iloc[:30], short, rtol=1e-12)

    def test_missing_last_observation_is_rejected(self):
        incomplete = self.history.drop(self.start - pd.Timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "连续"):
            forecast(incomplete, self.start)

    def test_scoring_uses_both_platform_totals_on_the_same_dates(self):
        actual = self.history[["purchase", "redeem"]].iloc[:30]
        scores = platform_metrics(actual, actual * [1.0, 0.5])
        self.assertAlmostEqual(scores["weighted"], 0.275)
        self.assertAlmostEqual(scores["weighted_over_30pct"], 0.55)
        with self.assertRaisesRegex(ValueError, "日期"):
            platform_metrics(actual, actual.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
