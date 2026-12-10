"""用已结束的季末月估计赎回曲线，并保留预测起点时可见的月内水平。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models import calendar_flow as calendar
from models import flow_dynamics as stage10


def _quarter_redemption(hist, baseline):
    """比较历史与当前季末月的走势。每条曲线都以本月前十天为参照。"""
    future = baseline.index
    adjusted = baseline.redeem.copy()
    periods = future.to_period("M")
    quarters = periods[future.month % 3 == 0].unique()
    if quarters.empty:
        return adjusted

    dates = hist.index.append(future)
    x = calendar._calendar(dates, include_quarter=False)
    observed = np.log(hist.redeem.clip(lower=1).to_numpy())[:, None]
    background = x @ calendar._calendar_fit(x[:len(hist)], observed)
    residual = pd.Series(np.r_[observed[:, 0], np.log(baseline.redeem)] - background[:, 0],
                         index=dates)
    holiday = calendar.calendar_frame(dates).holiday_phase.eq("during").to_numpy()
    opened = pd.Series((dates.weekday < 5) & ~holiday, index=dates)
    by_month = opened.groupby(dates.to_period("M"))
    position = 30 * by_month.cumsum() / by_month.transform("sum").clip(lower=1)
    ordinary = pd.Series(~holiday, index=dates)

    def month_curve(month, destination):
        idx = pd.date_range(month.start_time, month.end_time.normalize())
        values = residual.loc[idx].to_numpy()
        regular = ordinary.loc[idx].to_numpy()
        anchor = values[:10][regular[:10]]
        values = (values - np.median(anchor if len(anchor) else values[:10])).clip(-.65, .65)
        gap = destination[:, None] - position.loc[idx].to_numpy()
        weight = np.exp(-.5 * (gap / 3.) ** 2) * np.where(regular, 1., .2)
        return (weight @ values) / (weight.sum(axis=1) + .25)

    # 整个历史季末月都须可见，第一条记录落在月中时也不能算作完整月。
    complete = [p for p in hist.index.to_period("M").unique()
                if p.month % 3 == 0 and p.start_time >= hist.index[0]
                and p.end_time.normalize() < future[0]]
    if not complete:
        return adjusted
    for month in quarters:
        idx = future[periods == month]
        dest = position.loc[idx].to_numpy()
        target = np.median([month_curve(p, dest) for p in complete], axis=0)
        current = month_curve(month, dest)
        strength = .8 * np.minimum(1., idx.day.to_numpy() / 12)
        adjusted.loc[idx] *= np.exp(strength * np.clip(target - current, -.4, .4))
    return adjusted


def _purchase_pulse(hist, future):
    """以普通星期及慢趋势为参照，估计同组支付日的重复申购增量。"""
    stock = np.maximum(np.cumsum((hist.purchase - hist.redeem).to_numpy(dtype=float)), 1)
    spread = np.log(np.quantile(stock[-84:], .90) / np.quantile(stock[-84:], .10))
    stability = np.clip(1 - (spread - .07) / .23, 0, 1)
    result = np.zeros(len(future))
    if stability == 0:
        return result
    dates = hist.index
    x = calendar._calendar(dates)
    values = np.log(hist.purchase.clip(lower=1).to_numpy())
    residual = values - (x @ calendar._calendar_fit(x, values[:, None]))[:, 0]
    residual -= pd.Series(residual).rolling(35, center=True, min_periods=1).median().to_numpy()
    dates = dates[-200:]
    regular = calendar.calendar_frame(dates).holiday_phase.ne("during").to_numpy()
    weights = np.exp2((dates - future[0]).days.to_numpy() / 75) * np.where(regular, 1., .15)
    for days in ((1, 10, 15, 20), (2, 11, 16, 21)):
        w = weights * dates.day.isin(days)
        excess = w @ np.clip(residual[-len(w):], -.4, .4) / (w.sum() + 4)
        result[future.day.isin(days)] = .9 * stability * max(0., excess)
    return result


def _channel_adjustment(hist, baseline):
    """独立估计消费/申购与转出/申购的比值，再与原预测隐含的赎回比例比较。"""
    if not {"transfer", "consume"}.issubset(hist.columns):
        return np.zeros(len(baseline))
    components = hist[["transfer", "consume"]].to_numpy(dtype=float)
    if (components < 0).any() or not np.isfinite(components).all():
        raise ValueError("历史转出和消费金额必须非负且有限")
    amounts = hist[calendar.TARGETS].clip(lower=1).to_numpy()
    ratio = np.log(amounts[:, 1] / amounts[:, 0])
    pressure = ratio[-14:].mean() - ratio[-84:-14].mean()
    weight = .35 * (1 - np.clip((pressure - .05) / .35, 0, 1))
    if weight == 0:
        return np.zeros(len(baseline))

    dates = hist.index.append(baseline.index)
    x = np.column_stack([calendar._calendar(dates), dates.day == 1, dates.day == 2, dates.is_month_end])
    n = len(hist)
    # 小额平滑项单位为分。两条分项各自拟合，日历与训练窗口相同。
    ratios = np.log((components + 1e4) / (hist.purchase.to_numpy()[:, None] + 1e4))
    first = max(0, n - 260)
    train = x[first:n]
    values = ratios[first:]
    weights = np.exp2(np.arange(1-len(train), 1) / 90)

    def detrend(v):
        return v - pd.DataFrame(v).rolling(55, center=True, min_periods=1).mean().to_numpy()

    coef = calendar._robust_fit(detrend(train), detrend(values), weights,
                                1.5 * np.eye(x.shape[1]), .25, 4, student=True)
    shape = x @ coef
    level = calendar._trimmed_level(ratios - shape[:n], 70)
    expected = np.exp(shape[n:] + level).sum(axis=1)
    gap = np.clip(np.log(expected) - np.log(baseline.redeem / baseline.purchase).to_numpy(), -.5, .5)
    return weight * (gap - .85 * gap[:30].mean())


def forecast_versions(history, start, horizon=30):
    """从同一截止日生成已获 135 分的参照与季末修订。"""
    start = pd.Timestamp(start)
    if horizon < 1:
        raise ValueError("预测天数必须为正")
    hist = history.loc[history.index < start].sort_index()
    end = start + pd.Timedelta(days=max(horizon, 30) - 1)
    # 平滑季末时需要整月的日历。起点之后的数值全部取同一时刻发出的预测。
    if end.month % 3 == 0:
        end = end.to_period("M").end_time.normalize()
    original = stage10.forecast_versions(hist, start, (end - start).days + 1)
    base = original["stage10_candidate"]
    candidate = base.copy()
    if len(hist) >= 84:
        candidate["purchase"] *= np.exp(_purchase_pulse(hist, base.index))
        candidate["redeem"] = _quarter_redemption(hist, base) * np.exp(_channel_adjustment(hist, base))
    return {"stage8_online121": original["stage8_online121"].iloc[:horizon].copy(),
            "stage10_online135": base.iloc[:horizon].copy(),
            "stage11_candidate": candidate.iloc[:horizon].copy()}


def forecast(history, start, horizon=30):
    return forecast_versions(history, start, horizon)["stage11_candidate"]
