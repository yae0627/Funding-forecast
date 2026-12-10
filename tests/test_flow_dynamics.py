import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import flow_dynamics, score_flow


class FlowDynamicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-07-01", "2014-09-30")
        t = np.arange(len(dates))
        cls.history = pd.DataFrame({
            "purchase": 2e8 + .3e8 * np.cos(2 * np.pi * t / 7) + 1e7 * (dates.day == 10),
            "redeem": 1.9e8 + .2e8 * np.cos(2 * np.pi * t / 7 + .3),
            "mfd_7daily_yield": 5.2 - t / 1000,
        }, index=dates)

    def test_future_corruption_cannot_affect_historical_payday_fit(self):
        start = pd.Timestamp("2014-09-01")
        past = self.history.loc[self.history.index < start]
        modified = self.history.copy()
        modified.loc[start:, :] = np.nan
        expected = flow_dynamics.forecast(past, start)
        pd.testing.assert_frame_equal(expected, flow_dynamics.forecast(modified, start))
        self.assertTrue((expected > 0).all().all())

    def test_horizon_extension_and_calendar_boundary(self):
        short = flow_dynamics.forecast(self.history, "2014-09-01")
        long = flow_dynamics.forecast(self.history, "2014-09-01", 31)
        np.testing.assert_allclose(short, long.iloc[:30], rtol=1e-12)
        mask = flow_dynamics._pay_design(pd.DatetimeIndex(["2014-09-30"]))
        self.assertEqual(mask[0, 8], 1)  # 第三组的前一日：次日是 10 月 1 日

    def test_fallback_and_archived_reference(self):
        past = self.history.iloc[:65]
        start = past.index[-1] + pd.Timedelta(days=1)
        outputs = flow_dynamics.forecast_versions(past, start)
        pd.testing.assert_frame_equal(outputs["stage10_candidate"], outputs["stage9_7925356"])
        pd.testing.assert_frame_equal(outputs["stage9_7925356"], score_flow.forecast(past, start))


if __name__ == "__main__":
    unittest.main()
