"""在 121 分日历模型上校准月初、节假日与季末的 30 天资金预测。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models import calendar_flow as baseline


def _near_holiday(dates):
    mask = np.zeros(len(dates), dtype=bool)
    for name, first, last in baseline.HOLIDAYS:
        lead = 6 if name in ("国庆", "春节") else 3
        mask |= (dates >= pd.Timestamp(first) - pd.Timedelta(days=lead)) & (
            dates <= pd.Timestamp(last) + pd.Timedelta(days=3))
    return mask


def _score_correction(dates, phase, residual):
    """匹配月内位置、周末和假期阶段，用历史残差分布选择日级修正。"""
    n = len(residual)
    position = ((dates.day - 1) / dates.days_in_month).to_numpy()
    distance = np.abs(position[n:, None] - position[None, :n])
    distance = np.minimum(distance, 1 - distance) * 30.5
    weights = np.exp(-0.5 * (distance / 4) ** 2)
    weights *= np.exp2((np.arange(n) - n + 1) / 100)
    weekend = dates.weekday.to_numpy() >= 5
    weights *= np.where(weekend[n:, None] == weekend[None, :n], 1, 0.15)
    weights *= np.where(phase[n:, None] == phase[None, :n], 1, 0.10)

    local = pd.DataFrame(residual).rolling(35, center=True, min_periods=1).median()
    errors = np.clip(residual - local.to_numpy(), -1.1, 1.1)
    grid = np.linspace(-0.35, 0.35, 71)
    relative = np.abs(np.exp(grid - errors[:, :, None]) - 1)
    linear = np.maximum(0, 1 - relative / 0.30)
    utility = 0.5 * (linear + linear ** 2)
    rewards = np.einsum("hs,stg->htg", weights, utility) - (grid / 0.20) ** 2
    return grid[rewards.argmax(axis=-1)]


def _monthly_reference(hist, dates, x, stock, old):
    """在存量接近当前水平的近期样本上拟合月份截距，给特殊日期一个对照。"""
    n = len(hist)
    matched = np.flatnonzero(np.abs(np.log(stock / np.median(stock[-7:]))) < 0.2)
    lo = min(n - 56, max(n - 90, matched[0] if len(matched) else 0))
    months, groups = np.unique(hist.index[lo:].to_period("M"), return_inverse=True)
    month_intercepts = np.eye(len(months))[groups]
    day_distance = (dates.day.to_numpy() - 1)[:, None] - np.arange(31)
    daily_x = np.column_stack([x, 0.65 * np.exp(-0.5 * (day_distance / 1.1) ** 2)])
    train_x = np.column_stack([month_intercepts, daily_x[lo:n]])
    log_y = np.log(np.maximum(hist[baseline.TARGETS].iloc[lo:].to_numpy(), 1))
    penalty = np.diag([0.03] * len(months) + [0.7] * daily_x.shape[1])
    weights = np.exp2((np.arange(len(log_y)) - len(log_y) + 1) / 120)
    beta = baseline._robust_fit(train_x, log_y, weights, penalty, 0.25, 4)
    shape = daily_x @ beta[len(months):]
    level = np.exp(log_y - shape[lo:n])[-84:].mean(axis=0)
    raw = baseline.forecast(hist, dates[n], len(old), variant="adaptive")
    return np.exp(shape[n:]) * level * np.sqrt(old / raw.to_numpy())


def _month_start_factor(hist):
    cutoff = hist.index[-1] + pd.Timedelta(days=1)
    starts = pd.date_range(cutoff - pd.DateOffset(months=6), hist.index[-1], freq="MS")
    ratios = []
    for start in starts:
        if (start - hist.index[0]).days >= 84:
            past = baseline.forecast(hist, start, 1)
            ratios.append(hist.at[start, "purchase"] / past.purchase.iloc[0])
    return np.clip(np.median(ratios), 0.8, 1.35) if ratios else 1.0


def forecast_versions(history, start, horizon=30):
    """从同一截止日返回 121 分对照、整月替换试验和正式候选。"""
    start = pd.Timestamp(start)
    if horizon < 1:
        raise ValueError("预测天数必须为正")
    old_frame = baseline.forecast(history, start, max(30, horizon))
    hist = history.loc[history.index < start].sort_index()
    if len(hist) < 84:
        return {name: old_frame.iloc[:horizon].copy()
                for name in ("baseline_121", "whole_month_trial", "candidate")}

    future = old_frame.index
    old = old_frame.to_numpy()
    dates = hist.index.append(future)
    n = len(hist)
    calendar = baseline._calendar(dates)
    phase = baseline.calendar_frame(dates).holiday_phase.to_numpy()
    day = dates.day.to_numpy()
    left = dates.days_in_month.to_numpy() - day
    open_day = (dates.weekday.to_numpy() < 5) & (phase != "during")
    extra = np.column_stack([day == 1, day == 2, left == 0,
                             (day <= 3) & open_day, (left <= 2) & open_day])
    x = np.column_stack([calendar, extra])
    amounts = hist[baseline.TARGETS].to_numpy(dtype=float)
    log_y = np.log(np.maximum(amounts, 1))
    penalty = np.diag([0.7] * calendar.shape[1] + [3.0] * extra.shape[1])
    weights = np.exp2((np.arange(n) - n + 1) / 180)
    beta = baseline._robust_fit(baseline._detrend(x[:n]), baseline._detrend(log_y),
                                weights, penalty, 0.24, 5, student=True)
    shape = x @ beta
    residual = log_y - shape[:n]
    short = baseline._trimmed_level(residual, 21)
    long = np.array([baseline._trimmed_level(residual[:, 0], 84),
                     baseline._trimmed_level(residual[:, 1], 112)])
    noise = np.median(np.abs(np.diff(residual[-70:], axis=0)), axis=0)
    w = ((short - long) / (np.array([1.1, 0.6]) * noise + 0.02)) ** 2
    level = (long + w * short) / (1 + w)
    candidate = np.exp(shape[n:] + level + _score_correction(dates, phase, residual))

    rates = hist.mfd_7daily_yield.to_numpy()
    change = np.log(rates[-7:].mean() / rates[-35:-28].mean())
    stock = np.maximum(np.cumsum(amounts[:, 0] - amounts[:, 1]), 1)
    growth = np.log(stock[-7:].mean() / stock[-35:-7].mean())
    candidate *= np.exp(np.clip(1.5 * change, -0.20, 0.20))
    p, r = candidate[:30].mean(axis=0)
    candidate[:, 0] *= np.exp(0.6 * np.clip(-10 * change, 0, 1) * np.clip(np.log(r / p), -.35, .35))
    candidate[:, 1] *= np.exp(np.clip(growth, -.15, .15))
    p, r = candidate[:30].mean(axis=0)
    past_p, past_r = amounts[-84:].sum(axis=0)
    target_ratio = 0.0
    if min(past_p, past_r) > 0:
        target_ratio = np.log(past_p / past_r) * np.clip(.7 + 6 * change, .10, 1.3)
    gap = np.clip(target_ratio - np.log(p / r), -.30, .30)
    candidate *= np.exp(gap * np.array([.30, -.55]))

    holiday = _near_holiday(future)
    special = holiday | ((future.month % 3 == 0) & (future.day >= 16)) | future.is_month_end
    result = old.copy()
    result[:, 0] = np.sqrt(old[:, 0] * candidate[:, 0])
    spread = np.log(np.quantile(stock[-84:], .90) / np.quantile(stock[-84:], .10))
    mix = .4 * np.clip(1 - (spread - .07) / .23, 0, 1)
    if mix > 0:
        reference = _monthly_reference(hist, dates, x, stock, old)
        candidate *= (reference / candidate) ** mix
    trust = np.clip(1 - (spread - .3), .15, 1)
    whole_month = old * (candidate / old) ** trust
    # 假期与季末重叠的样本很少，收缩季末四项的合计效应。
    quarter_beta = beta[calendar.shape[1] - 4:calendar.shape[1]]
    whole_month[holiday] *= np.exp(-.35 * (calendar[n:][holiday, -4:] @ quarter_beta))
    result[special] = whole_month[special]
    first = future.day == 1
    if first.any():
        result[first, 0] = old[first, 0] * _month_start_factor(hist)
    return {name: pd.DataFrame(values[:horizon], index=future[:horizon], columns=baseline.TARGETS)
            for name, values in [("baseline_121", old), ("whole_month_trial", whole_month),
                                 ("candidate", result)]}


def forecast(history, start, horizon=30):
    """一次预测从 start 开始的整段日期。"""
    return forecast_versions(history, start, horizon)["candidate"]
