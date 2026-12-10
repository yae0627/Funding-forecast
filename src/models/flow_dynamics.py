"""按历史支付日误差和近期赎回压力修订阶段 9 的整月预测。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models import calendar_flow as calendar
from models import score_flow as stage9

# 3 月 24 日已有四大行快捷支付限额下调的公开报道。给新时期积累样本的时间。
PAYMENT_CHANGE = pd.Timestamp("2014-03-24")


def _pay_design(dates):
    """自然日支付周期及前一日、后两日的响应。仅依赖已知日历。"""
    columns = []
    for days in [(5, 10, 15, 20, 25), (10, 20), (1,), (15,)]:
        for lag in (-1, 0, 1, 2):
            columns.append((dates - pd.Timedelta(days=lag)).day.isin(days))
    return np.column_stack(columns).astype(float)


def _purchase_profile(history, start, future):
    # 只重建截至 start 已有实际值的预测日。跨月档案以当时的月初重新拟合。
    errors = []
    origins = pd.date_range(history.index[0], start - pd.Timedelta(days=1), freq="MS")
    for origin in origins:
        if (origin - history.index[0]).days < 84:
            continue
        length = min(30, (start - origin).days)
        pred = stage9.forecast(history, origin, length).purchase
        actual = history.loc[pred.index, "purchase"]
        residual = np.log(actual.clip(lower=1) / pred.clip(lower=1))
        errors.append(residual - residual.median())
    if not errors:
        return np.zeros(len(future))

    # 二月的 30 天预测与三月初重合，同一自然日只占一个权重。
    series = pd.concat(errors).groupby(level=0).mean()
    dates = pd.DatetimeIndex(series.index)
    # 前后各七天须在档案中连续存在，防止跨越未评估的 31 日而混淆星期。
    use = (dates[14:] - dates[:-14]).days == 14
    if not use.any():
        return np.zeros(len(future))
    x = _pay_design(dates)
    y = series.to_numpy()
    x = (x[7:-7] - (x[:-14] + x[14:]) / 2)[use]
    y = (y[7:-7] - (y[:-14] + y[14:]) / 2)[use]
    middle = dates[7:-7][use]
    weights = np.exp2(((middle - start).days.to_numpy() + 1) / 55)
    on_holiday = calendar.calendar_frame(middle).holiday_phase.eq("during").to_numpy()
    weights *= np.where(on_holiday, .12, 1.)
    beta = np.zeros(x.shape[1])
    penalty = 6 * np.eye(len(beta))
    for _ in range(4):
        residual = y - x @ beta
        weighted = x.T * (weights / (1 + (residual / .22) ** 2))
        beta = np.linalg.solve(weighted @ x + penalty, weighted @ y)
    pattern = _pay_design(future) @ beta
    return np.clip(pattern - pattern[:30].mean(), -.28, .28)


def _ratio_profile(history, future):
    amounts = np.maximum(history[calendar.TARGETS].to_numpy(dtype=float), 1)
    log_ratio = np.log(amounts[:, 0] / amounts[:, 1])
    dates = history.index.append(future)
    ph = calendar.calendar_frame(dates).holiday_phase.to_numpy()
    closed = (dates.weekday >= 5) | (ph == "during")
    angle = 2 * np.pi * dates.day.to_numpy() / 30.5
    x = np.column_stack([np.eye(7)[dates.weekday], np.sin(angle), np.cos(angle), closed])
    n = len(history)
    values = log_ratio[-280:, None]
    train = x[max(0, n - 280):n]

    def detrend(v):
        return v - pd.DataFrame(v).rolling(70, center=True, min_periods=1).mean().to_numpy()

    weights = np.exp2(np.arange(-len(train) + 1, 1) / 90)
    coef = calendar._robust_fit(detrend(train), detrend(values), weights,
                                1.4 * np.eye(x.shape[1]), .26, 4, student=True)[:, 0]
    shape = x @ coef
    level = calendar._trimmed_level(log_ratio - shape[:n], 70)
    return shape[n:] + level


def forecast_versions(history, start, horizon=30):
    """同一信息截止日重建线上 121 分对照、阶段 9 和本轮候选。"""
    start = pd.Timestamp(start)
    if horizon < 1:
        raise ValueError("预测天数必须为正")
    hist = history.loc[history.index < start].sort_index()
    reference = stage9.forecast_versions(hist, start, max(30, horizon))
    previous = reference["candidate"]
    versions = {"stage8_online121": reference["baseline_121"].iloc[:horizon].copy(),
                "stage9_7925356": previous.iloc[:horizon].copy()}
    if len(hist) < 84:
        versions["stage10_candidate"] = previous.iloc[:horizon].copy()
        return versions

    dates = previous.index
    b = previous.to_numpy(dtype=float)
    amounts = np.maximum(hist[calendar.TARGETS].to_numpy(dtype=float), 1)
    net = np.log(amounts[:, 1] / amounts[:, 0])
    pressure = net[-14:].mean() - net[-84:-14].mean()
    reliance = .65 * (.12 + .88 * np.clip((pressure - .05) / .45, 0, 1))
    ratio_gap = np.clip(_ratio_profile(hist, dates) - np.log(b[:, 0] / b[:, 1]), -.45, .45)
    redeem_shape = -reliance * (ratio_gap - ratio_gap[:30].mean())

    maturity = np.clip((start - PAYMENT_CHANGE).days / 75, 0, 1)
    purchase_shape = 1.25 * maturity * _purchase_profile(hist, start, dates) if maturity else 0.
    result = b.copy()
    result[:, 0] *= np.exp(np.clip(purchase_shape, -.30, .30))
    result[:, 1] *= np.exp(np.clip(redeem_shape, -.30, .30))

    # 先对照存量变化再估算赎回周转速度。小幅收缩两侧月度水平修正。
    stock = np.maximum(np.cumsum(hist.purchase.to_numpy() - hist.redeem.to_numpy()), 1)
    change = np.log(amounts[-28:, 1].mean() / amounts[-70:-28, 1].mean())
    turnover = change - np.log(stock[-28:].mean() / stock[-70:-28].mean())
    ref_p, ref_r = amounts[-84:].mean(axis=0)
    proj_p, proj_r = b[:30].mean(axis=0)
    imbalance = np.log((ref_r / ref_p) / (proj_r / proj_p))
    result *= np.exp(.25 * maturity * np.clip([-turnover, imbalance], -.35, .35))
    versions["stage10_candidate"] = pd.DataFrame(result[:horizon], index=dates[:horizon],
                                                  columns=calendar.TARGETS)
    return versions


def forecast(history, start, horizon=30):
    return forecast_versions(history, start, horizon)["stage10_candidate"]
