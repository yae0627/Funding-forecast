import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import holiday_week


class HolidayWeekTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-07-01", "2014-10-31")
        t = np.arange(len(dates))
        weekday = np.array([1.35, 1.18, 1.05, .9, .79, .70, .66])[dates.weekday]
        cls.history = pd.DataFrame({"purchase": 1.9e8 * weekday * (1 + .02 * np.sin(t / 4)),
                                    "redeem": 1.92e8 * weekday, "mfd_7daily_yield": 5.1 - t / 2000},
                                   index=dates)

    def test_mid_autumn_forecast_uses_only_known_data_and_has_stable_prefix(self):
        start = pd.Timestamp("2014-09-01")
        hist = self.history.loc[self.history.index < start]
        expected = holiday_week.forecast(hist, start)
        corrupt = self.history.copy()
        corrupt.loc[start:] = np.nan
        pd.testing.assert_frame_equal(expected, holiday_week.forecast(corrupt, start))
        longer = holiday_week.forecast(hist, start, 35)
        np.testing.assert_allclose(expected, longer.iloc[:30], rtol=1e-12)

    def test_regular_month_with_flat_assets_reproduces_incumbent(self):
        h = self.history.copy()
        h["purchase"] = h.redeem
        out = holiday_week.forecast_versions(h, "2014-08-01")
        pd.testing.assert_frame_equal(out["stage12_candidate"], out["stage11_candidate"])

    def test_shift_respects_shortened_week_and_sign_of_previous_adjustment(self):
        from models import calendar_flow as c
        h = self.history.loc[:"2014-08-31"]
        idx = pd.date_range("2014-09-01", periods=30)
        design = c._calendar(h.index.append(idx))
        beta = c._calendar_fit(design[:len(h)], np.log(h[c.TARGETS].to_numpy()))
        base = pd.DataFrame(np.exp(design[len(h):] @ beta), index=idx, columns=c.TARGETS)
        shift = holiday_week._holiday_shift(h, base)
        self.assertGreater(shift[8, 0], 0.)  # 9 月 9 日周二复工，对照周一
        self.assertLess(shift[-1, 0], 0.)    # 国庆前周二是最后一个开放日
        self.assertTrue((shift[12:25] == 0).all())
        base.loc["2014-09-30"] *= .4
        np.testing.assert_array_equal(holiday_week._holiday_shift(h, base)[-1], np.zeros(2))
