"""将阶段 10 与两个历史提交及周期因子对照放在相同预测日上复核。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import numpy as np
import pandas as pd
from models import calendar_flow, score_flow, flow_dynamics
from models.evaluate_score import digest, proxy_scores, monotone_score_range
from models.score_flow import _near_holiday

TARGETS = calendar_flow.TARGETS


def cycle_reference(history, start):
    """以此前六个完整月的星期及日期因子重估公开教学基线。"""
    month_start = start.to_period("M").start_time
    h = history.loc[(history.index >= month_start - pd.DateOffset(months=6))
                    & (history.index < month_start), TARGETS]
    by_week = h.groupby(h.index.weekday).mean() / h.mean()
    weekday_exposure = by_week.loc[h.index.weekday].set_axis(h.index)
    by_day = h.groupby(h.index.day).mean() / weekday_exposure.groupby(h.index.day).mean()
    dates = pd.date_range(start, periods=30)
    return pd.DataFrame(by_day.loc[dates.day].to_numpy() * by_week.loc[dates.weekday].to_numpy(),
                        columns=TARGETS, index=dates)


def main():
    h = calendar_flow.load_history()
    months = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
    dev = set(months[:4]) | set(pd.date_range("2014-03-01", "2014-06-01", freq="7D"))
    dev.update(pd.to_datetime(["2014-03-15", "2014-04-15", "2014-05-15"]))
    groups = {
        "month_starts": months, "may_august": months[2:], "july_august": months[-2:],
        "development": sorted(dev),
        "frozen_offset_check": pd.to_datetime(["2014-07-04", "2014-07-11", "2014-07-18",
                                               "2014-07-25", "2014-08-02"]),
        "short_holiday_days": pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"]),
        "early_growth": pd.to_datetime(["2013-12-01", "2014-01-01", "2014-02-01"]),
    }
    folds = {}
    for start in sorted(set().union(*groups.values())):
        predictions = flow_dynamics.forecast_versions(h, start)
        predictions["cycle_reference"] = cycle_reference(h, start)
        folds[start] = {name: pred.round() for name, pred in predictions.items()}

    summaries, bounds, records = {}, {}, {}
    for group, origins in groups.items():
        pairs = []
        rows = []
        for start in origins:
            pred = folds[start]
            dates = pred["stage10_candidate"].index
            subset = "all_days"
            if group == "short_holiday_days":
                subset = "holiday_days"
                dates = dates[_near_holiday(dates)]
            actual = h.loc[dates, TARGETS]
            pairs.append((actual.to_numpy(), pred["stage9_7925356"].loc[dates].to_numpy(),
                          pred["stage10_candidate"].loc[dates].to_numpy()))
            key = (str(start.date()), subset)
            if key not in records:
                models = {}
                for name, frame in pred.items():
                    predicted = frame.loc[dates]
                    error = np.abs(predicted.to_numpy() / actual.to_numpy() - 1)
                    daily = np.maximum(1 - error / .30, 0).mean(axis=0)
                    models[name] = {**proxy_scores(actual, predicted),
                                    "purchase_linear_points": float(135 * daily[0]),
                                    "redeem_linear_points": float(165 * daily[1])}
                records[key] = {"origin": key[0], "subset": subset, "days": len(dates), "models": models}
            rows.extend({"model": name, **scores} for name, scores in records[key]["models"].items())
        summaries[group] = pd.DataFrame(rows).groupby("model").mean().to_dict("index")
        bounds[group] = monotone_score_range(pairs)

    reference = digest(score_flow.forecast(h, pd.Timestamp("2014-09-01")))
    expected = "949e306fbc60e66c520dfee3feac39f5023b060acb78c50147f148ba9f102005"
    result = {"stage9_reference_commit": "7925356", "stage9_sha256_lf": reference,
              "stage9_matches_archive": reference == expected, "stage9_online_score": None,
              "stage10_online_score": 135, "stage10_score_source": "user-reported Tianchi result",
              "scoring": "Linear and quadratic proxies normalized to 300. Real scoring curve undisclosed.",
              "selection": "March-June and known July/August month starts informed selection. "
                           "Five offset origins evaluated after freezing; outcome dates overlap.",
              "groups": {group: [str(o.date()) for o in origins] for group, origins in groups.items()},
              "summary": summaries, "historical_monotone_delta_bounds": bounds,
              "records": list(records.values())}
    path = _env.REPORTS / "dynamics_backtest.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for start in months:
        models = records[(str(start.date()), "all_days")]["models"]
        print(start.date(), {name: round(values["linear_300"], 2) for name, values in models.items()})



if __name__ == "__main__":
    main()
