"""从原始流水聚合 16 个观测变量，构造申购与赎回共用的日历。

日历回归依据 ChuanyuXue 教学案例第 5、6 讲。神经网络的特征顺序参考
wonder37-debug 的 CAHE 方法。对应版本和文献链接见本目录 README。
"""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import _env  # noqa: E402
from models.calendar_flow import TARGETS, MAKEUP_DAYS, HOLIDAYS  # noqa: E402

DAY = pd.Timedelta(days=1)
EPOCH = pd.Timestamp("2014-03-31")
ISSUE = pd.Timestamp("2014-09-01")
TRAIN_FIELDS = [
    "total_purchase_amt",
    "total_redeem_amt",
    "purchase_bank_amt",
    "purchase_bal_amt",
    "consume_amt",
    "tftocard_amt",
    "tftobal_amt",
]
CLOSURES = pd.DatetimeIndex([d for _, a, b in HOLIDAYS for d in pd.date_range(a, b)])
WEEKEND_CLOSURES = [
    pd.date_range(a, periods=4)
    for _, a, b in HOLIDAYS
    if pd.Timestamp(a).weekday() == 5 and (pd.Timestamp(b) - pd.Timestamp(a)).days == 2
]


def read_ledger(until):
    """先按预测起点截断，再按用户计算首次出现日期并汇总。"""
    columns = ["report_date", "user_id", "tBalance", "yBalance", *TRAIN_FIELDS]
    ledger = pd.read_csv(_env.DATA_RAW / "user_balance_table.csv", usecols=columns)
    ledger = ledger.loc[ledger.report_date < int(until.strftime("%Y%m%d"))].copy()
    ledger["day"] = pd.to_datetime(ledger.report_date.astype(str), format="%Y%m%d")
    if ledger[columns].isna().any().any() or ledger.duplicated(["user_id", "day"]).any():
        raise ValueError("截止日前有字段缺失或重复的用户日流水")
    ledger["paid"] = ledger.total_purchase_amt.gt(0)
    ledger["redeemed"] = ledger.total_redeem_amt.gt(0)
    ledger["new"] = ledger.day.eq(ledger.groupby("user_id").day.transform("min"))
    grouped = ledger.groupby("day")
    daily = grouped[TRAIN_FIELDS + ["paid", "redeemed", "new", "tBalance"]].sum()
    daily["prev_median"] = grouped.yBalance.median()
    daily.rename(columns=dict(zip(TRAIN_FIELDS[:2], TARGETS)), inplace=True)
    for filename, fields in [
        ("mfd_day_share_interest.csv", ["mfd_daily_yield", "mfd_7daily_yield"]),
        ("mfd_bank_shibor.csv", ["Interest_O_N", "Interest_1_W"]),
    ]:
        rates = pd.read_csv(_env.DATA_RAW / filename)
        rates.index = pd.to_datetime(rates.mfd_date.astype(str), format="%Y%m%d")
        daily = daily.join(rates[fields].reindex(daily.index).ffill().fillna(0))
    if not daily.index.equals(pd.date_range("2013-07-01", until - DAY)):
        raise ValueError("训练期交易日期不完整")
    return daily


def calendar_features(dates, *, through_september=False):
    """赎回模型的假期距离止于九月，申购模型还使用已知的国庆放假安排。"""
    week = dates.weekday.to_numpy()
    day = dates.day.to_numpy()
    holidays = (
        CLOSURES[CLOSURES <= ISSUE + pd.offsets.MonthEnd()] if through_september else CLOSURES
    )
    leave = dates.isin(holidays)
    extra = dates.isin(MAKEUP_DAYS)
    weekend = week >= 5
    work = (~weekend & ~leave) | extra
    left = holidays.searchsorted(dates, side="left") - 1
    right = holidays.searchsorted(dates, side="right")
    last_day = holidays.take(left.clip(0, len(holidays) - 1))
    next_day = holidays.take(right.clip(0, len(holidays) - 1))
    lead = np.where(right == len(holidays), 7, (next_day - dates).days).clip(0, 7)
    lag = np.where(left < 0, 7, (dates - last_day).days).clip(0, 7)
    theta, phase = 2 * np.pi * week / 7, 2 * np.pi * day / 31
    return pd.DataFrame(
        {
            "weekday": week,
            "day": day,
            "holiday": leave,
            "makeup": extra,
            "weekend": weekend,
            "work": work,
            "monday_off": (week == 0) & leave,
            "first_three": day <= 3,
            "midmonth": (day >= 10) & (day <= 20),
            "late": day >= 26,
            "week_sin": np.sin(theta),
            "week_cos": np.cos(theta),
            "month_sin": np.sin(phase),
            "month_cos": np.cos(phase),
            "lead": lead,
            "lag": lag,
            "reopen": (lag == 1) & ~leave,
        },
        index=dates,
    )


def _since(event):
    positions = np.arange(len(event))
    return positions - np.maximum.accumulate(np.where(event, positions, -1))


def _bucket(distance):
    return np.where(distance <= 5, distance, 10)


@lru_cache(1)
def course_calendar():
    """固定日历列也供神经网络使用，列的顺序影响随机初始化后的变量对应关系。"""
    dates = pd.date_range(EPOCH, "2014-10-14")
    flags = calendar_features(dates)
    wd = dates.weekday.to_numpy()
    week = dates.isocalendar().week.to_numpy(dtype=int)
    leave = flags.holiday.to_numpy()
    working = flags.work.to_numpy()
    start = leave & ~np.r_[False, leave[:-1]]
    finish = leave & ~np.r_[leave[1:], False]
    prev = np.r_[False, working[:-1]]
    prev[1] = False  # 课程第一条训练日的前一天按边界缺失处理。
    to_break = _since(~working[::-1])[::-1]
    return pd.DataFrame(
        {
            "to_break": to_break,
            "to_open": _since(working[::-1])[::-1],
            "since_work": _since(working),
            "sat": wd == 5,
            "sun": wd == 6,
            "since_break": _since(~working),
            "leave": leave,
            "tue": wd == 1,
            "wed": wd == 2,
            "mon": wd == 0,
            "midweek": np.abs(wd - 3),
            "since_end": _bucket(_since(finish)),
            "thu": wd == 3,
            "finish": finish,
            "start": start,
            "fri": wd == 4,
            "prev_work": prev,
            "week_2": week % 4 == 2,
            "week_3": week % 4 == 3,
            "month_start": _bucket(dates.day),
            "since_holiday": _bucket(_since(leave)),
            "pay_interaction": to_break * np.abs(wd - 1),
            "working": working,
            "to_sat": abs(wd - 5),
            "before_reopen": ~working & np.r_[working[1:], False],
            "working_sunday": working & (wd == 6),
            "first_after": np.r_[False, finish[:-1]],
            "second_day": dates.day == 2,
            "week_interaction": abs(wd - 5) * wd,
        },
        index=dates,
        dtype=float,
    )


def monthly_rates(history, dates):
    """每月更新星期申购比率及赎回的月内因子，限于本次起报时可见的数据。"""
    months = dates.to_period("M")
    rates = np.full((len(dates), 2), np.nan)
    for period in months.unique():
        prior = history.loc[history.index < period.start_time, TARGETS]
        if prior.empty:
            continue
        target = dates[months == period]
        by_week = prior.groupby(prior.index.weekday).mean()
        daily_weight = by_week.redeem.reindex(prior.index.weekday)
        exposure = daily_weight.groupby(prior.index.day).sum()
        # 三月只有 31 日一个观测，完整月数从四月计起。
        count = len(prior.index.to_period("M").unique()) - 1
        denominator = exposure.reindex(target.day).replace(0, np.nan).to_numpy()
        rates[months == period, 0] = (
            by_week.purchase.reindex(target.weekday) / prior.purchase.mean()
        )
        rates[months == period, 1] = (
            by_week.redeem.reindex(target.weekday).to_numpy() * count / denominator
        )
    fill = pd.DataFrame(rates).median().fillna(1.0).to_numpy()
    return pd.DataFrame(np.where(np.isnan(rates), fill, rates), index=dates)


def purchase_level(history, dates):
    """以日历最小二乘回归估计申购。星期指示变量同时表示了距周内特定日的距离。"""
    data = history.loc[EPOCH:, TARGETS]
    span = pd.date_range(EPOCH, dates[0] + pd.offsets.MonthEnd())
    columns = [
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
        "leave",
        "start",
        "finish",
        "since_break",
        "since_holiday",
        "since_end",
        "to_break",
        "to_open",
        "since_work",
        "prev_work",
        "week_2",
        "week_3",
        "month_start",
        "pay_interaction",
    ]
    x = course_calendar().loc[span, columns]
    x = pd.concat([x, monthly_rates(data, span)], axis=1)
    train = data.loc["2014-04-01":]
    beta = np.linalg.lstsq(x.loc[train.index].values, train.purchase.values, rcond=None)[0]
    return x.loc[dates].values @ beta


def design(block, forecast_dates):
    observed = block.loc[block.index < forecast_dates[0]]
    recent = observed.tail(56)
    records = recent.to_numpy(dtype=float)
    normalized = (records / np.maximum(np.abs(records).mean(0), 1e-6) - 1).clip(-5, 5)
    window = recent[TARGETS]
    profiles = window.groupby(window.index.weekday).median().reindex(forecast_dates.weekday)
    anchor = (
        profiles.to_numpy() * (window.tail(14).mean() / window.mean()).clip(0.7, 1.4).to_numpy()
    )
    flags = calendar_features(forecast_dates)
    special = np.column_stack(
        [
            flags.work,
            flags.holiday,
            flags.makeup,
            (flags.lead <= 3) & ~flags.holiday,
            (flags.lag <= 3) & ~flags.holiday,
        ]
    )
    distances = course_calendar().reindex(forecast_dates).fillna(0.0).to_numpy().clip(0, 10) / 10
    rates = np.ones((len(forecast_dates), 2))
    if observed.index[-1] >= EPOCH:
        end = observed.index[-1] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd()
        support = pd.date_range(EPOCH, end)
        rates = (
            monthly_rates(observed.loc[EPOCH:], support).reindex(forecast_dates).fillna(1.0).values
        )
    future = np.column_stack(
        [np.eye(7)[forecast_dates.weekday], forecast_dates.day / 31, special, distances, rates]
    )
    return normalized, future, anchor
