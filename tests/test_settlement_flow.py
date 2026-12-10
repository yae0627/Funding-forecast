import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import flow_dynamics, settlement_flow


class SettlementFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-07-01", "2014-09-30")
        t = np.arange(len(dates))
        weekly = 2 * np.pi * t / 7
        quarter = (dates.month % 3 == 0) * np.maximum(0., dates.day.to_numpy() - 8) / 26
        r = 2e8 * np.exp(.11 * np.sin(weekly) + .26 * quarter)
        consume = r * (.28 + .08 * (dates.weekday >= 5))
        cls.history = pd.DataFrame({"purchase": 2.7e8 * np.exp(.22 * np.cos(weekly)),
                                    "redeem": r, "consume": consume, "transfer": r - consume,
                                    "mfd_7daily_yield": 5.4 - t / 1500}, index=dates)

    def test_june_midmonth_only_uses_realized_part_of_quarter(self):
        start = pd.Timestamp("2014-06-11")
        past = self.history.loc[self.history.index < start]
        changed = self.history.copy()
        changed.loc[start:] = np.nan
        pred = settlement_flow.forecast_versions(changed, start)
        pd.testing.assert_frame_equal(pred["stage11_candidate"], settlement_flow.forecast(past, start))
        pd.testing.assert_frame_equal(pred["stage10_online135"], flow_dynamics.forecast(past, start))

    def test_extending_horizon_into_next_month_preserves_prefix(self):
        # 8 月底发布时，月底工作日总数和 9 月曲线都要覆盖完整九月。
        short = settlement_flow.forecast(self.history, "2014-08-26", 9)
        long = settlement_flow.forecast(self.history, "2014-08-26", 42)
        np.testing.assert_allclose(short, long.iloc[:len(short)], rtol=1e-12)
        self.assertTrue(np.isfinite(long).all().all())
        self.assertTrue((long > 0).all().all())

    def test_quarter_effect_stops_at_month_boundary(self):
        start = pd.Timestamp("2014-06-23")
        history = self.history.drop(columns=["consume", "transfer"])
        versions = settlement_flow.forecast_versions(history, start)
        old = versions["stage10_online135"]
        new = versions["stage11_candidate"]
        np.testing.assert_array_equal(new.loc["2014-07", "redeem"], old.loc["2014-07", "redeem"])
        self.assertGreater(abs(new.loc["2014-06", "redeem"] - old.loc["2014-06", "redeem"]).max(), 1.)

    def test_partial_first_quarter_is_excluded(self):
        past = self.history.loc["2013-09-12":"2013-11-30"]
        idx = pd.date_range("2013-12-01", "2013-12-31")
        base = pd.DataFrame({"redeem": np.repeat(2e8, len(idx))}, index=idx)
        pd.testing.assert_series_equal(settlement_flow._quarter_redemption(past, base), base.redeem)


if __name__ == "__main__":
    unittest.main()
