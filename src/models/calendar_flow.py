"""整段申赎预测。所有金额、收益率和水平估计都截在预测起点前一天。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _env
from analysis.common import load_daily
from features.build import HOLIDAYS, calendar_frame

TARGETS = ["purchase", "redeem"]
MAKEUP_DAYS = pd.to_datetime([
    "2013-09-22", "2013-09-29", "2013-10-12", "2014-01-26",
    "2014-02-08", "2014-05-04", "2014-09-28", "2014-10-11",
])


def load_history() -> pd.DataFrame:
    daily = load_daily().set_index("report_date")
    rates = pd.read_csv(_env.DATA_RAW / "mfd_day_share_interest.csv",
                        usecols=["mfd_date", "mfd_7daily_yield"])
    rates.index = pd.to_datetime(rates.mfd_date.astype(str), format="%Y%m%d")
    return daily.join(rates.mfd_7daily_yield, validate="one_to_one")


def _closed_gaps(closed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每一天之前和之后连续休市的天数（不含当天）。"""
    pos = np.arange(len(closed))
    previous = np.maximum.accumulate(np.where(closed, -1, pos))
    following = np.minimum.accumulate(np.where(closed, len(pos), pos)[::-1])[::-1]
    previous_open = np.concatenate(([-1], previous[:-1]))
    next_open = np.concatenate((following[1:], [len(pos)]))
    return pos - previous_open - 1, next_open - pos - 1


def _calendar(dates: pd.DatetimeIndex, *, include_quarter: bool = True) -> np.ndarray:
    # 补足两端的周末，使同一历史日期的特征与预测长度无关。
    padded = pd.date_range(dates[0] - pd.Timedelta(days=12),
                           dates[-1] + pd.Timedelta(days=12))
    cal = calendar_frame(padded)
    weekend = padded.dayofweek >= 5
    holiday = cal.holiday_phase.eq("during").to_numpy()
    extra_gaps = [
        np.log1p(actual - normal)[12:-12]
        for actual, normal in zip(_closed_gaps(weekend | holiday), _closed_gaps(weekend))
    ]
    cal = cal.iloc[12:-12]
    holiday = holiday[12:-12]
    workweek = dates.dayofweek < 5
    open_day = workweek & ~holiday
    phase = 2 * np.pi * (dates.day - 1) / dates.days_in_month
    cols = [dates.dayofweek == i for i in range(7)]
    cols += [np.sin(phase), np.cos(phase), holiday, holiday & workweek,
             cal.holiday_type.isin(["国庆", "春节"]), dates.isin(MAKEUP_DAYS),
             cal.holiday_phase.eq("pre3"), cal.holiday_phase.eq("post1")]

    eve = np.zeros(len(dates), dtype=bool)
    edge = eve.copy()
    long_eve = eve.copy()
    near_long = eve.copy()
    for name, first, last in HOLIDAYS:
        until = (pd.Timestamp(first) - dates).days
        since = (dates - pd.Timestamp(last)).days
        eve |= until == 1
        edge |= (until == 0) | (since == 0)
        if name in ("春节", "国庆"):
            long_eve |= until == 1
            near_long |= (until <= 7) & (since <= 7)
    cols.extend([eve, edge, long_eve])
    for mask in (open_day, holiday):
        cols.extend([0.75 * near_long * mask * gap for gap in extra_gaps])

    if not include_quarter:
        return np.column_stack(cols).astype(float)

    quarter = dates.to_period("Q")
    left = (quarter.end_time.normalize() - dates).days
    elapsed = (dates - quarter.start_time).days
    tail = np.maximum(0, 1 - left / 14)
    cols.extend([tail, np.maximum(0, 1 - elapsed / 14),
                 0.5 * (left < 14), 0.5 * tail * workweek])
    return np.column_stack(cols).astype(float)


def _detrend(values: np.ndarray) -> np.ndarray:
    local = pd.DataFrame(values).rolling(41, center=True, min_periods=1).mean()
    return values - local.to_numpy()


def _robust_fit(x, y, weights, penalty, cutoff, iterations, *, student=False):
    xtw = x.T * weights
    coef = np.linalg.solve(xtw @ x + penalty, xtw @ y)
    for j in range(y.shape[1]):
        for _ in range(iterations):
            error = np.abs(y[:, j] - x @ coef[:, j])
            if student:
                robust = 1 / (1 + (error / cutoff) ** 2)
            else:
                robust = np.minimum(1, cutoff / np.maximum(error, 1e-8))
            xtw = x.T * (weights * robust)
            coef[:, j] = np.linalg.solve(xtw @ x + penalty, xtw @ y[:, j])
    return coef


def _calendar_fit(x: np.ndarray, log_amount: np.ndarray) -> np.ndarray:
    """阶段 8 的去趋势 Huber 回归，保留线上 121 分版本的参数。"""
    weights = np.exp2((np.arange(len(x)) - len(x) + 1) / 90)
    return _robust_fit(_detrend(x), _detrend(log_amount), weights,
                       0.7 * np.eye(x.shape[1]), 0.27, 3)


def _trimmed_level(residual: np.ndarray, days: int) -> np.ndarray:
    recent = np.sort(residual[-days:], axis=0)
    trim = len(recent) // 8
    return recent[trim:len(recent) - trim].mean(axis=0)


def forecast(history: pd.DataFrame, start: pd.Timestamp, horizon: int = 30,
             *, variant: str = "full") -> pd.DataFrame:
    """一次预测整个窗口。fixed / adaptive / yield 供逐项消融对照。"""
    start = pd.Timestamp(start)
    if horizon < 1 or variant not in {"fixed", "adaptive", "yield", "full"}:
        raise ValueError("预测天数必须为正，variant 必须是 fixed / adaptive / yield / full")
    hist = history.loc[history.index < start, [*TARGETS, "mfd_7daily_yield"]].sort_index()
    if len(hist) < 35 or not hist.index.equals(pd.date_range(hist.index[0], start - pd.Timedelta(days=1))):
        raise ValueError("预测起点前需要至少 35 个连续、无重复的历史日")
    amounts = hist[TARGETS].to_numpy(dtype=float)
    rates = hist.mfd_7daily_yield.to_numpy(dtype=float)
    if not np.isfinite(hist.to_numpy()).all() or (amounts < 0).any() or (rates <= 0).any():
        raise ValueError("历史金额必须非负且有限，收益率必须为正且有限")

    dates = pd.date_range(start, periods=max(horizon, 30))
    design = _calendar(hist.index.append(dates))
    n = len(hist)
    log_amount = np.log(np.maximum(amounts, 1))
    shape = design @ _calendar_fit(design[:n], log_amount)
    residual = log_amount - shape[:n]
    short = _trimmed_level(residual, 21)
    level = short
    if variant != "fixed":
        long = _trimmed_level(residual, 84)
        noise = np.median(np.abs(np.diff(residual[-70:], axis=0)), axis=0)
        weight = np.square((short - long) / (0.6 * noise + 0.02))
        level = (long + weight * short) / (1 + weight)
    result = np.exp(shape[n:] + level)

    # 只观测到起点前的收益率。比较两个相隔四周的七天均值。
    rate_change = np.log(rates[-7:].mean() / rates[-35:-28].mean())
    if variant in {"yield", "full"}:
        result *= np.exp(np.clip(1.5 * rate_change, -0.20, 0.20))
    if variant == "full":
        # 收益率回落时，按整段日历调整后的水平收缩申赎差额。
        p_mean, r_mean = result[:30].mean(axis=0)
        shrink = 0.6 * np.clip(-10 * rate_change, 0, 1)
        result[:, 0] *= np.exp(shrink * np.clip(np.log(r_mean / p_mean), -0.35, 0.35))
        # 用可见历史的累计净申购近似存量，限制规模变化对赎回的影响。
        stock = np.maximum(np.cumsum(amounts[:, 0] - amounts[:, 1]), 1)
        growth = np.log(stock[-7:].mean() / stock[-35:-7].mean())
        result[:, 1] *= np.exp(np.clip(growth, -0.15, 0.15))
    return pd.DataFrame(result[:horizon], index=dates[:horizon], columns=TARGETS)
