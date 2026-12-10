"""按资金增长的转向和长假前后的交易周位置修订整月预测。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.build import HOLIDAYS
from models import calendar_flow as calendar
from models import settlement_flow as stage11
from models.score_flow import _near_holiday


def _purchase_growth(hist, days):
    if len(hist) < 90:
        return np.zeros(days)
    assets = np.cumsum(hist.purchase.to_numpy(dtype=float) - hist.redeem.to_numpy()).clip(1.)
    levels = np.log(assets)
    rates = np.log(hist.mfd_7daily_yield.to_numpy())
    growth = levels[-7:].mean() - levels[-35:-28].mean()
    previous = levels[-35:-28].mean() - levels[-63:-56].mean()
    rate_change = rates[-7:].mean() - rates[-35:-28].mean()
    expansion = np.clip((growth - .025) / .15, 0., 1.)
    change = .4 * expansion * max(growth, 0.) * np.tanh((growth - previous + 1.5 * rate_change) / .1)
    return np.clip(change * np.minimum(np.arange(1, days + 1), 30) / 17, -.48, .55)


def _holiday_shift(hist, baseline):
    future = baseline.index
    edges = []
    for _, first, last in HOLIDAYS:
        start, end = pd.Timestamp(first), pd.Timestamp(last)
        while (start - pd.Timedelta(days=1)).weekday() >= 5:
            start -= pd.Timedelta(days=1)
        while (end + pd.Timedelta(days=1)).weekday() >= 5:
            end += pd.Timedelta(days=1)
        if (end - start).days < 2:
            continue
        before = (start - future).days.to_numpy()
        after = (future - end).days.to_numpy()
        # 节前最后一个开放日对照普通周五，复工首日对照普通周一。
        for distance, role in ((before, 5 - before), (after, after - 1)):
            keep = (distance >= 1) & (distance <= 4) & (future.weekday < 5) & (future.weekday != role)
            if keep.any():
                edges.append((keep, role[keep], distance[keep]))
    delta = np.zeros((len(future), 2))
    if not edges:
        return delta
    n = len(hist)
    design = calendar._calendar(hist.index.append(future))
    coef = calendar._calendar_fit(design[:n], np.log(hist[calendar.TARGETS].clip(lower=1).to_numpy()))
    x = design[n:]
    log_pred = np.log(baseline.to_numpy())
    offsets = (log_pred - x @ coef)[:30]
    ordinary = ~_near_holiday(future[:30])
    level = np.median(offsets[ordinary] if ordinary.any() else offsets, axis=0)
    # 同一日历模型给出没有假期效应时的水平，避免重复扣减已预测的节前低谷。
    normal_x = x.copy()
    # 前九列为星期与月内正余弦，末四列为季末特征，中间为假期项。
    normal_x[:, 9:-4] = 0
    existing = log_pred - normal_x @ coef - level
    for keep, role, distance in edges:
        proposed = coef[role] - coef[future.weekday[keep]]
        direction = np.sign(proposed)
        remaining = np.maximum(0., np.abs(proposed) - np.maximum(0., existing[keep] * direction))
        delta[keep] = direction * remaining * np.exp(-(distance[:, None] - 1) / 4.)
    return .65 * np.clip(delta, -.30, .30)


def forecast_versions(history, start, horizon=30):
    if horizon < 1:
        raise ValueError("预测天数必须为正")
    start = pd.Timestamp(start)
    hist = history.loc[history.index < start].sort_index()
    versions = stage11.forecast_versions(hist, start, max(30, horizon))
    baseline = versions["stage11_candidate"]
    shift = _holiday_shift(hist, baseline)
    shift[:, 0] += _purchase_growth(hist, len(baseline))
    versions["stage12_candidate"] = baseline * np.exp(shift)
    return {name: value.iloc[:horizon].copy() for name, value in versions.items()}


def forecast(history, start, horizon=30):
    return forecast_versions(history, start, horizon)["stage12_candidate"]
