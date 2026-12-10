"""以阶段 8 的实际提交为基准，复核日级阈值命中率和两种离线代理积分。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import numpy as np
import pandas as pd
from models.calendar_flow import TARGETS, forecast as previous_forecast, load_history
from models.common import TARGET_WEIGHTS, platform_metrics, rel_error
from models.score_flow import forecast_versions, _near_holiday


def proxy_scores(actual, predicted):
    if actual.empty:
        raise ValueError("计算积分至少需要一个目标日")
    values = platform_metrics(actual, predicted)
    error = rel_error(actual[TARGETS].to_numpy(), predicted[TARGETS].to_numpy())
    linear = np.maximum(0, 1 - error / .30)
    values["linear_300"] = float(300 * linear.mean(axis=0) @ TARGET_WEIGHTS)
    values["quadratic_300"] = float(300 * (linear ** 2).mean(axis=0) @ TARGET_WEIGHTS)
    for pct in (5, 10, 15, 20, 25, 30):
        values[f"hit_{pct}pct"] = float((error <= pct / 100).mean(axis=0) @ TARGET_WEIGHTS)
    return values


def digest(frame):
    canonical = frame.round().astype("int64").to_csv(header=False, date_format="%Y%m%d",
                                                     lineterminator="\n")
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def monotone_score_range(folds):
    """同一组历史日的代理分差界。单调映射可表示为不同误差阈值的加权组合。"""
    baseline, candidate, weights = [], [], []
    for actual, previous, new in folds:
        baseline.extend(rel_error(actual, previous).ravel())
        candidate.extend(rel_error(actual, new).ravel())
        weights.extend(np.tile(TARGET_WEIGHTS, len(actual)) / (len(folds) * len(actual)))
    limits = np.unique(np.clip([0, .30, *baseline, *candidate], 0, .30))

    def cdf(errors):
        order = np.argsort(errors)
        mass = np.r_[0, np.cumsum(np.asarray(weights)[order])]
        return mass[np.searchsorted(np.asarray(errors)[order], limits, side="right")]

    difference = 300 * (cdf(candidate) - cdf(baseline))
    return {"lower_delta": float(difference.min()), "upper_delta": float(difference.max())}


def main():
    history = load_history()
    month_starts = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
    dev = set(pd.date_range("2014-03-01", "2014-06-01", freq="7D")) | set(month_starts[:4])
    dev.update(pd.to_datetime(["2014-03-15", "2014-04-15", "2014-05-15"]))
    groups = {
        "development_month_starts": month_starts[:4],
        "development_overlapping": sorted(dev),
        "may_august": month_starts[2:],
        "july_august_month_starts": month_starts[-2:],
        "other_late_origins": pd.to_datetime(["2014-07-08", "2014-07-15", "2014-07-22",
                                              "2014-07-29", "2014-08-02"]),
        "short_holiday_days": pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"]),
        "early_growth": pd.to_datetime(["2013-12-01", "2014-01-01", "2014-02-01"]),
    }
    records = []
    paired_errors = {group: [] for group in groups}
    for start in sorted(set().union(*groups.values())):
        versions = forecast_versions(history, start)
        for group, origins in groups.items():
            if start not in origins:
                continue
            dates = pd.date_range(start, periods=30)
            if group == "short_holiday_days":
                dates = dates[_near_holiday(dates)]
            actual = history.loc[dates, TARGETS]
            paired_errors[group].append((actual.to_numpy(),
                                         versions["baseline_121"].loc[dates].round().to_numpy(),
                                         versions["candidate"].loc[dates].round().to_numpy()))
            for name, pred in versions.items():
                scores = proxy_scores(actual, pred.loc[dates].round())
                records.append(dict(group=group, origin=str(start.date()), model=name,
                                    evaluated_days=len(dates), **scores))
    rows = pd.DataFrame(records)
    summary = {}
    for group, folds in rows.groupby("group"):
        metrics = folds.drop(columns=["origin", "group", "evaluated_days"])
        summary[group] = metrics.groupby("model").mean().to_dict("index")

    previous = previous_forecast(history, pd.Timestamp("2014-09-01"))
    checksum = digest(previous)
    archived = "99550dbf8258d55484bd3bb61e6884f5eced8dfd9778cf1fcb6aa295eb22ee80"
    report = {
        "online_reference": {"commit": "cb81baa", "score": 121, "max_score": 300,
                             "csv_sha256_lf": checksum, "matches_archive": checksum == archived},
        "candidate_online_score": None,
        "official_rule": "https://tianchi.aliyun.com/competition/entrance/3/information?from=oldUrl",
        "proxy_definition": "300 * mean(0.45 * k(purchase_error) + 0.55 * k(redeem_error)); "
                            "k(e)=max(1-e/0.30,0) or its square; not the undisclosed official mapping",
        "aggregation": "Equal-weight mean of origins within each group. Holiday subset scores "
                       "are normalized to 300 for comparison. Overlapping origins reuse outcomes.",
        "validation": "July/August were revisited after the whole-month trial lost both months.",
        "records": records, "summary": summary,
        "historical_monotone_delta_bounds": {
            group: monotone_score_range(folds) for group, folds in paired_errors.items()},
    }
    path = _env.REPORTS / "score_backtest.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(rows[rows.group == "may_august"].pivot(index="origin", columns="model",
                                                 values="linear_300").round(2))
    print(f"已写出 {path}")


if __name__ == "__main__":
    main()
