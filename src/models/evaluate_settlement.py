"""在相同的 30 天窗口上比较线上 135 分版与本轮预测。"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import pandas as pd
from models.calendar_flow import TARGETS, load_history
from models.evaluate_score import digest, proxy_scores
from models.score_flow import _near_holiday
from models.settlement_flow import forecast_versions

BASE = "stage10_online135"
NEW = "stage11_candidate"


def main():
    history = load_history()
    months = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
    development = set(pd.date_range(months[0], months[3], freq="7D")) | set(months[:4])
    development.update(pd.to_datetime(["2014-03-15", "2014-04-15", "2014-05-15"]))
    groups = {
        "development": sorted(development),
        "month_starts": months, "may_august": months[2:], "july_august": months[-2:],
        "quarter_starts": pd.to_datetime(["2013-12-01", "2014-03-01", "2014-06-01"]),
        "frozen_quarter_offsets": pd.to_datetime([
            "2013-12-09", "2013-12-16", "2014-03-05", "2014-03-12", "2014-03-19",
            "2014-06-05", "2014-06-10", "2014-06-17", "2014-06-24"]),
        "frozen_july_offsets": pd.date_range("2014-07-02", "2014-07-30", freq="7D"),
        "short_holiday_days": pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"]),
    }
    # 季末赎回最早可用一个完整历史季度的 12 月，至最后可评分的连续 30 天。
    daily_origins = pd.date_range("2013-12-01", history.index[-1] - pd.Timedelta(days=29))
    forecasts = {}
    for origin in sorted(set(daily_origins).union(*groups.values())):
        variants = forecast_versions(history.loc[history.index < origin], origin)
        forecasts[origin] = {m: variants[m].round() for m in (BASE, NEW)}

    records = []
    for group, dates in groups.items():
        for origin in dates:
            preds = forecasts[origin]
            idx = preds[NEW].index
            if group == "short_holiday_days":
                idx = idx[_near_holiday(idx)]
            actual = history.loc[idx, TARGETS]
            for model, result in preds.items():
                scores = proxy_scores(actual, result.loc[idx])
                records.append({"group": group, "origin": str(origin.date()), "model": model,
                                "days": len(idx), **scores})
    rows = pd.DataFrame(records)
    summary = {}
    for group, frame in rows.groupby("group"):
        summary[group] = frame.drop(columns=["days", "origin", "group"]).groupby("model").mean().to_dict("index")
    audit = []
    for origin in daily_origins:
        reference = forecasts[origin][BASE]
        actual = history.loc[reference.index, TARGETS]
        row = {"origin": str(origin.date())}
        for name, pred in forecasts[origin].items():
            scores = proxy_scores(actual, pred)
            for key in ("linear_300", "quadratic_300", "weighted"):
                row[f"{name}_{key}"] = scores[key]
        audit.append(row)
    audit = pd.DataFrame(audit)
    audit.to_csv(_env.REPORTS / "settlement_daily_audit.csv", index=False, float_format="%.8f")
    change = audit[f"{NEW}_linear_300"] - audit[f"{BASE}_linear_300"]
    audit_summary = {"first": audit.origin.iloc[0], "last": audit.origin.iloc[-1],
                    "origins": len(change), "improved": int((change > 1e-8).sum()),
                    "unchanged": int((change.abs() <= 1e-8).sum()), "regressed": int((change < -1e-8).sum()),
                    "mean_linear_delta": float(change.mean()), "median_linear_delta": float(change.median())}
    submitted = forecast_versions(history, pd.Timestamp("2014-09-01"))
    archived = "4af5e7906cc1adef28a6579e728fb2b8206af50a87c36fcfe3a898313fb5abcb"
    if digest(submitted[BASE]) != archived:
        raise ValueError("135 分参照与原提交的文件不一致")
    report = {
        "online_reference": {"commit": "781b276f24a22c1e6c9b34880864950e09b09f79",
                             "score": 135, "max_score": 300, "source": "user-reported Tianchi result",
                             "csv_sha256_lf": archived},
        "candidate_online_score": None, "candidate_csv_sha256_lf": digest(submitted[NEW]),
        "selection": "Development origins and March-August month starts informed selection. "
                     "July offsets and quarter-end offsets were scored after freezing parameters. "
                     "Overlapping windows reuse observations and quarter ends have few independent months.",
        "metric": "300 times the 45/55 weighted average of max(1-relative_error/0.30,0) or its square. "
                  "Tianchi has not disclosed its intermediate scoring curve.",
        "groups": {g: [str(d.date()) for d in origins] for g, origins in groups.items()},
        "summary": summary, "daily_audit": audit_summary, "records": records}
    path = _env.REPORTS / "settlement_backtest.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(rows.groupby(["group", "model"]).linear_300.mean().unstack().round(2))


if __name__ == "__main__":
    main()
