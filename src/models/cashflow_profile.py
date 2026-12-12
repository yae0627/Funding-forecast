"""以 135 分版为锚，分别刻画日常申赎、假期和有资金净流入的季末。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models import calendar_flow as calendar
from models import holiday_week, settlement_flow


def _holiday_offsets(dates):
    """距放假、复工的自然日数。长短假的调休按已公布的日历区分。"""
    short = np.zeros(len(dates), dtype=bool)
    lead = np.full(len(dates), 30)
    lag = lead.copy()
    short_lead = np.zeros_like(short)
    short_lag = np.zeros_like(short)
    long_lead = np.zeros_like(short)
    for _, first, last in calendar.HOLIDAYS:
        start, end = pd.Timestamp(first), pd.Timestamp(last)
        before = (start - dates).days.to_numpy()
        after = (dates - end).days.to_numpy()
        lead = np.minimum(lead, np.where(before > 0, before, 30))
        lag = np.minimum(lag, np.where(after > 0, after, 30))
        if (end - start).days == 2:
            short |= (dates >= start) & (dates <= end)
            short_lead |= (before >= 1) & (before <= 4)
            short_lag |= (after >= 1) & (after <= 4)
        elif (end - start).days >= 5:
            long_lead |= (before >= 1) & (before <= 6)
    return lead, lag, short, short_lead, short_lag, long_lead


def _typical_week(hist, reference, ordinary):
    """以最近八周的同星期交易量估计周内形状，以本次预测的普通日校准水平。"""
    h = hist.tail(56)
    holidays = calendar.calendar_frame(h.index).holiday_phase.eq("during").to_numpy()
    use = ~(holidays | h.index.isin(calendar.MAKEUP_DAYS))
    weights = np.exp2(np.arange(1 - len(h), 1) / 55)
    amounts = h[calendar.TARGETS].to_numpy().clip(1)
    week = []
    for day in range(7):
        marked = (h.index.weekday == day) & use
        if not marked.any():
            marked = h.index.weekday == day
        week.append(np.average(amounts[marked], axis=0, weights=weights[marked]))
    week = np.array(week)
    ratio = reference.to_numpy()[:30] / week[reference.index.weekday[:30]]
    select = ordinary[:30]
    return week * np.median(ratio[select] if select.any() else ratio, axis=0)


def _channel_shape(hist, reference):
    """分别估计消费与转出相对申购的比例。只用合计比例的日间变化。"""
    if not {"consume", "transfer"}.issubset(hist.columns):
        return np.zeros(len(reference))
    history = hist.tail(280)
    dates = history.index.append(reference.index)
    lead, lag, *_ = _holiday_offsets(dates)
    holiday = calendar.calendar_frame(dates).holiday_phase.eq("during").to_numpy()
    angle = 2 * np.pi * (dates.day - .5) / dates.days_in_month
    quarter_end = (dates.month % 3 == 0) & (dates.day >= 16)
    x = np.column_stack([np.eye(7)[dates.weekday], np.sin(angle), np.cos(angle),
                         holiday, lead == 1, lag == 1, quarter_end])
    parts = history[["consume", "transfer"]].to_numpy(dtype=float)
    smooth = .01 * parts[-70:].mean(axis=0)
    ratios = np.log(np.maximum(parts + smooth, 1.) / history.purchase.to_numpy()[:, None].clip(1))
    n = len(history)
    weights = np.exp2(np.arange(1 - n, 1) / 150)

    def center(values):
        trend = pd.DataFrame(values).rolling(55, center=True, min_periods=1).mean()
        return values - trend.to_numpy()

    beta = calendar._robust_fit(center(x[:n]), center(ratios), weights,
                                1.3 * np.eye(x.shape[1]), .26, 4, student=True)
    shape = x @ beta
    level = calendar._trimmed_level(ratios - shape[:n], 35)
    expected = np.maximum(np.exp(shape[n:] + level) * reference.purchase.to_numpy()[:, None] - smooth,
                          1.).sum(axis=1)
    gap = np.log(expected / reference.redeem.to_numpy()).clip(-.55, .55)
    return .42 * (gap - gap[:30].mean()).clip(-.45, .45)


def _cycle(hist, dates, start, period_mean, *, use_week_average=False):
    """估计月内日期因子，除去历史同一日期的星期组成。"""
    h = hist.loc[start:, "purchase"].clip(lower=1)
    holidays = calendar.calendar_frame(h.index).holiday_phase.eq("during").to_numpy()
    h = h.loc[~(holidays | h.index.isin(calendar.MAKEUP_DAYS))]
    weekday = h.groupby(h.index.weekday).mean()
    expected = weekday.reindex(h.index.weekday).set_axis(h.index)
    effect = h.groupby(h.index.day).mean() / expected.groupby(h.index.day).mean()
    predicted = weekday.loc[dates.weekday].to_numpy() * effect.reindex(dates.day, fill_value=1.).to_numpy()
    normalizer = weekday.loc[dates.weekday[:30]].mean() if use_week_average else predicted[:30].mean()
    return predicted * max(1., period_mean) / normalizer


def _purchase_cycle(hist, reference, work, payday, holiday):
    dates = reference.index
    first = max(hist.index[0], (dates[0].to_period("M") - 6).start_time)
    recent_weeks = hist.purchase.iloc[-56:].to_numpy().reshape(8, 7).mean(axis=1)
    salary = _cycle(hist, dates, first, np.median(recent_weeks), use_week_average=True)

    # 周末更容易被早期的快速扩张干扰，仅取资金存量接近当前规模的时期。
    stock = (hist.purchase - hist.redeem).cumsum().clip(lower=1)
    close = np.abs(np.log(stock / stock.tail(14).median())) < .25
    eligible = stock.index[close]
    since = eligible[0] if len(eligible) else dates[0]
    month = since.to_period("M") + int(since.day > 10)
    start = max(first, month.start_time)
    if (dates[0] - start).days < 45:
        start = dates[0] - pd.Timedelta(days=65)
    weekends = _cycle(hist, dates, start, reference.purchase.iloc[:30].mean())
    return np.where(work & payday, salary,
                    np.where((dates.weekday >= 5) & ~holiday & ~payday, weekends, np.nan))


def _adjust_breaks(result, week, dates, work, payday, offsets):
    """假期的最后一天参照周日。复工首日参照周一，支付日的申购另行估计。"""
    _, lag, inside, before, after, extended = offsets
    weekday = dates.weekday.to_numpy()
    makeup = dates.isin(calendar.MAKEUP_DAYS)
    last_day = dates.isin([pd.Timestamp(end) for _, _, end in calendar.HOLIDAYS])

    def adjust(mask, role, weights):
        gap = np.log(week[role[mask]] / result[mask]).clip(-.52, .52)
        result[mask] *= np.exp(weights * gap)

    adjust(inside, np.where(last_day, 6, 5), .62)
    reopen = np.where(work | makeup, lag - 1, weekday)
    adjust(after & ~payday, reopen, .60)
    adjust(after & payday, reopen, [0., .60])
    adjust(before & work, weekday, [0., .25])
    adjust(extended & work, weekday, .35)
    adjust(makeup, np.where(lag <= 2, 0, 4), .50)


def _midmonth_reference(hist, dates):
    """以相同星期的普通日为基准，减弱月中个别大额转出的影响。"""
    recent = hist.tail(56)
    index = recent.index
    lead, lag, *_ = _holiday_offsets(index)
    holiday = calendar.calendar_frame(index).holiday_phase.eq("during").to_numpy()
    quarter_end = (index.month % 3 == 0) & (index.day >= 16)
    skip = (holiday | index.isin(calendar.MAKEUP_DAYS) | quarter_end |
            (index.days_in_month - index.day < 2) | index.day.isin([1, 10, 15, 20]) |
            (lead <= 3) | (lag <= 3))
    fields = ["consume", "transfer"] if {"consume", "transfer"}.issubset(hist) else ["redeem"]
    normal = recent.loc[~skip, fields]
    if normal.empty:
        normal = recent[fields]
    medians = normal.groupby(normal.index.weekday).median().sum(axis=1)
    return medians.reindex(dates.weekday, fill_value=normal.median().sum()).to_numpy().clip(1.)


def _redeem_reference(hist, dates):
    """去除月内和事件效应后，重建普通星期的典型赎回额。"""
    design = calendar._calendar(hist.index, include_quarter=False)
    y = np.log(hist.redeem.clip(lower=1).to_numpy())
    beta = calendar._calendar_fit(design, y[:, None])[:, 0]
    level = np.median((y - design @ beta)[-84:])
    return np.exp(level + beta[dates.weekday])


def _profile(hist, versions):
    anchor = versions["stage10_online135"]
    dates = anchor.index
    days = dates.day.to_numpy()
    holiday = calendar.calendar_frame(dates).holiday_phase.eq("during").to_numpy()
    makeup = dates.isin(calendar.MAKEUP_DAYS)
    work = (dates.weekday < 5) & ~holiday
    payday = np.isin(days, (1, 10, 15, 20))
    offsets = _holiday_offsets(dates)
    lead = offsets[0]
    regular = ~(holiday | makeup | payday | (dates.days_in_month - days < 3))
    week = _typical_week(hist, anchor, regular)
    result = anchor.to_numpy(dtype=float, copy=True)
    result[days > 3, 1] *= np.exp(_channel_shape(hist, anchor)[days > 3])
    _adjust_breaks(result, week, dates, work, payday, offsets)

    typical = week[dates.weekday, 0]
    result[work, 0] *= np.exp(.60 * np.log(typical[work] / result[work, 0]).clip(0., .28))
    result[:, 0] *= np.exp(holiday_week._purchase_growth(hist, len(dates)).clip(-.26, .22))
    target = _purchase_cycle(hist, anchor, work, payday, holiday | makeup)
    use = np.isfinite(target)
    result[use, 0] *= np.exp(.45 * np.log(target[use] / result[use, 0]).clip(-.33, .33))

    # 只在近期净流入时采用历史季末的额外抬升，避免与分渠道修正重复叠加。
    purchases, redemptions = hist[calendar.TARGETS].tail(56).sum()
    strength = np.clip(np.log(max(1., purchases) / max(1., redemptions)) / .12, 0., 1.)
    if strength > 0 and (dates.month % 3 == 0).any():
        quarter = np.log(versions["stage11_candidate"].redeem / anchor.redeem).to_numpy()
        quarter -= settlement_flow._channel_adjustment(hist, anchor)
        result[:, 1] *= np.exp(.8 * strength * quarter.clip(0., .30))

    ordinary = _redeem_reference(hist, dates)
    weight = np.maximum(.65 * (work & (lead <= 4)), .32 * (work & (days <= 2)))
    result[:, 1] *= np.exp(weight * np.log(ordinary / result[:, 1]).clip(-.4, .4))
    middle = work & (days >= 10) & (days <= 20)
    typical_redeem = _midmonth_reference(hist, dates)
    excess = np.log(typical_redeem[middle] / result[middle, 1]).clip(-.25, 0.)
    result[middle, 1] *= np.exp(.35 * excess)
    return result


def forecast_versions(history, start, horizon=30):
    """同一截止日重建两个实测版本和新候选。"""
    if horizon < 1:
        raise ValueError("预测天数必须为正")
    start = pd.Timestamp(start)
    hist = history.loc[history.index < start].sort_index()
    versions = holiday_week.forecast_versions(hist, start, max(30, horizon))
    anchor = versions["stage10_online135"]
    old = versions["stage12_candidate"]
    # 前 100 天样本不足，随后用 140 天逐步提高月内分布模型的权重。
    if len(hist) <= 100:
        result = anchor if len(hist) < 84 else old
    else:
        weight = min(1., (len(hist) - 100) / 140)
        refined = _profile(hist, versions)
        result = old * np.exp(weight * np.log(refined / old.to_numpy()))
    return {"stage8_online121": versions["stage8_online121"].iloc[:horizon].copy(),
            "stage10_online135": anchor.iloc[:horizon].copy(),
            "stage12_online131": old.iloc[:horizon].copy(),
            "candidate": result.iloc[:horizon].copy()}


def forecast(history, start, horizon=30):
    return forecast_versions(history, start, horizon)["candidate"]
