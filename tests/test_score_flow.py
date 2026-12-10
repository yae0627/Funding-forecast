import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import calendar_flow, score_flow
from models.evaluate_score import monotone_score_range, proxy_scores


class ScoreForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        idx = pd.date_range("2013-07-01", "2014-09-30")
        t = np.arange(len(idx))
        cls.history = pd.DataFrame({
            "purchase": 2.2e8 + 4e7 * np.cos(2 * np.pi * t / 7) + t * 15000,
            "redeem": 2.0e8 + 3e7 * np.cos(2 * np.pi * t / 7 + .3),
            "mfd_7daily_yield": 5.8 - t / 900,
        }, index=idx)

    def test_future_values_cannot_change_the_full_month(self):
        start = pd.Timestamp("2014-09-01")
        past = self.history.loc[self.history.index < start]
        corrupt = self.history.copy()
        corrupt.loc[start:] = np.nan
        expected = score_flow.forecast(past, start)
        pd.testing.assert_frame_equal(expected, score_flow.forecast(corrupt, start))
        self.assertEqual(len(expected), 30)
        self.assertTrue((expected > 0).all().all())

    def test_first_30_days_match_the_31_day_diagnostic(self):
        a = score_flow.forecast(self.history, "2014-07-01", 31)
        b = score_flow.forecast(self.history, "2014-07-01", 30)
        np.testing.assert_allclose(a.iloc[:30], b, rtol=1e-12)

    def test_ordinary_redemption_uses_verified_reference(self):
        versions = score_flow.forecast_versions(self.history, "2014-08-01")
        expected = calendar_flow.forecast(self.history, "2014-08-01")
        pd.testing.assert_frame_equal(versions["baseline_121"], expected)
        pd.testing.assert_series_equal(versions["candidate"].redeem, expected.redeem)

    def test_short_history_uses_reference(self):
        h = self.history.iloc[:55]
        start = h.index[-1] + pd.Timedelta(days=1)
        pd.testing.assert_frame_equal(score_flow.forecast(h, start), calendar_flow.forecast(h, start))

    def test_surrogate_payoffs_and_cutoff(self):
        actual = self.history[calendar_flow.TARGETS].iloc[:30]
        self.assertAlmostEqual(proxy_scores(actual, actual)["linear_300"], 300)
        scores = proxy_scores(actual, actual * [1.15, 1.0])
        self.assertAlmostEqual(scores["linear_300"], 232.5)
        self.assertAlmostEqual(scores["quadratic_300"], 198.75)
        bad = proxy_scores(actual, actual * 1.31)
        self.assertEqual(bad["linear_300"], 0)
        self.assertEqual(bad["hit_30pct"], 0)

    def test_monotone_bounds_respect_weights_and_ties(self):
        actual = np.full((30, 2), 100.0)
        result = monotone_score_range([(actual, actual * [1.5, 1], actual)])
        for bound in result.values():
            self.assertAlmostEqual(bound, 135)


if __name__ == "__main__":
    unittest.main()
