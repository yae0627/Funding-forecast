import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import cashflow_profile, holiday_week


class CashflowProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-07-01", "2014-10-31")
        t = np.arange(len(dates))
        week = np.array([1.35, 1.16, 1.12, 1.08, .92, .72, .74])[dates.weekday]
        redeem = 2e8 * week * (1 + .15 * np.sin(t / 10))
        cls.history = pd.DataFrame({
            "purchase": 2.1e8 * week * (1 + .2 * dates.day.isin([1, 10, 15, 20])),
            "redeem": redeem, "consume": .25 * redeem, "transfer": .75 * redeem,
            "mfd_7daily_yield": 5.3 - t / 1000,
        }, index=dates)

    def test_channel_and_cycle_fit_ignore_future_observations(self):
        start = pd.Timestamp("2014-09-01")
        past = self.history.loc[self.history.index < start]
        expected = cashflow_profile.forecast(past, start)
        changed = self.history.copy()
        changed.loc[start:] = np.nan
        pd.testing.assert_frame_equal(cashflow_profile.forecast(changed, start), expected)
        self.assertTrue((expected > 0).all().all())

    def test_forecast_prefix_survives_quarter_and_holiday_boundary(self):
        start = pd.Timestamp("2014-08-25")
        versions = cashflow_profile.forecast_versions(self.history, start)
        longer = cashflow_profile.forecast(self.history, start, 44)
        np.testing.assert_allclose(versions["candidate"], longer.iloc[:30], rtol=1e-12)
        previous = holiday_week.forecast_versions(self.history, start)
        pd.testing.assert_frame_equal(versions["stage10_online135"], previous["stage10_online135"])
        pd.testing.assert_frame_equal(versions["stage12_online131"], previous["stage12_candidate"])

    def test_recent_net_outflow_suppresses_extra_quarter_bump(self):
        start = pd.Timestamp("2014-09-01")
        hist = self.history.loc[self.history.index < start].copy()
        hist.loc[hist.index[-56:], "purchase"] = .95 * hist.redeem.tail(56)
        versions = holiday_week.forecast_versions(hist, start)
        original = cashflow_profile._profile(hist, versions)
        versions["stage11_candidate"].redeem *= 1.6
        np.testing.assert_allclose(original, cashflow_profile._profile(hist, versions))

    def test_both_short_breaks_in_one_window(self):
        dates = pd.date_range("2014-04-01", periods=30)
        _, _, holiday, before, after, _ = cashflow_profile._holiday_offsets(dates)
        self.assertTrue(holiday[4:7].all())
        self.assertTrue(before[:4].all())
        self.assertTrue(before[-4:].all())
        self.assertTrue(after[7:11].all())

    def test_fallback_for_history_without_component_columns(self):
        short = self.history.iloc[:70].drop(columns=["consume", "transfer"])
        result = cashflow_profile.forecast_versions(short, "2013-09-09")
        pd.testing.assert_frame_equal(result["candidate"], result["stage10_online135"])
        with self.assertRaises(ValueError):
            cashflow_profile.forecast(short, "2013-09-09", 0)


if __name__ == "__main__":
    unittest.main()
