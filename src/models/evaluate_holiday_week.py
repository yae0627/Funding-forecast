"""在同一信息截止日上复核阶段 10、11、12，保留 8 月及上一年 9 月的结果。"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import pandas as pd
from models.holiday_week import forecast_versions
from models.calendar_flow import TARGETS, load_history
from models.evaluate_score import digest, proxy_scores
from models.score_flow import _near_holiday

BASE = "stage11_candidate"
NEW = "stage12_candidate"
MODELS = ["stage10_online135", BASE, NEW]


def main():
    history = load_history()
    origins = pd.date_range("2013-12-01", history.index[-1] - pd.Timedelta(days=29))
    months = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
    groups = {
        "previous_september": pd.to_datetime(["2013-09-01", "2013-09-09", "2013-09-16"]),
        "daily": origins, "month_starts": months, "april_august": months[1:],
        "quarter_month_starts": pd.to_datetime(["2013-12-01", "2014-03-01", "2014-06-01"]),
        "development": sorted(set(pd.date_range(months[0], months[3], freq="5D")) | set(months[:4])),
        "july_selection": pd.to_datetime(["2014-06-14", "2014-06-21", "2014-06-28", "2014-07-01"]),
        "august_revisited": pd.to_datetime(["2014-08-01", "2014-08-02"]),
        "early": pd.to_datetime(["2013-12-01", "2014-01-01", "2014-02-01"]),
        "short_holiday_days": pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"]),
    }
    rows, holidays = [], []
    for start in sorted(set(origins) | set(groups["previous_september"])):
        variants = forecast_versions(history.loc[history.index < start], start)
        for name in MODELS:
            pred = variants[name].round()
            actual = history.loc[pred.index, TARGETS]
            rows.append({"origin": start, "model": name, **proxy_scores(actual, pred)})
            if start in groups["short_holiday_days"]:
                mask = _near_holiday(pred.index)
                holidays.append({"origin": start, "model": name, **proxy_scores(actual[mask], pred[mask])})
    frame = pd.DataFrame(rows)
    compact = frame.pivot(index="origin", columns="model", values=["linear_300", "quadratic_300", "weighted"])
    compact.columns = [f"{model}_{metric}" for metric, model in compact.columns]
    compact.loc[origins].to_csv(_env.REPORTS / "holiday_week_daily.csv", float_format="%.8f")
    summary = {}
    for key, dates in groups.items():
        group = pd.DataFrame(holidays) if key == "short_holiday_days" else frame[frame.origin.isin(dates)]
        table = group.drop(columns="origin").groupby("model").mean()
        pair = group.pivot(index="origin", columns="model", values="linear_300")
        delta = pair[NEW] - pair[BASE]
        summary[key] = {
            "origins": len(pair), "scores": table.to_dict("index"),
            "improved": int((delta > 1e-8).sum()), "regressed": int((delta < -1e-8).sum()),
            "ties": int((delta.abs() <= 1e-8).sum()), "min_delta": float(delta.min()),
            "worst_origin": str(delta.idxmin().date()), "max_delta": float(delta.max())}
    sept = forecast_versions(history, pd.Timestamp("2014-09-01"))
    archived = {"stage10_online135": "4af5e7906cc1adef28a6579e728fb2b8206af50a87c36fcfe3a898313fb5abcb",
                BASE: "ba2dd1f487b3bea1377438d5cd34e5f7cc5955a55320e30fa8ee3fec1c794897"}
    hashes = {name: digest(sept[name]) for name in MODELS}
    if any(hashes[m] != expected for m, expected in archived.items()):
        raise ValueError("历史提交未能逐字节复现")
    report = {"online_scores": {"stage10_online135": 135, BASE: None, NEW: 131},
              "stage12_score_source": "User-reported Tianchi result for e776a61.",
              "stage11_status": "User confirmed 01d0fb6 was not submitted to Tianchi.",
              "csv_sha256_lf": hashes,
              "selection": "A broader account model lost August after its parameters were frozen. "
                           "The revised calendar specialist was selected after examining that loss. "
                           "July and August therefore do not provide a blind test. September 2013 was "
                           "checked as a historical stress case. Rolling outcomes overlap.",
              "groups": {k: [str(o.date()) for o in dates] for k, dates in groups.items() if k != "daily"},
              "summary": summary}
    (_env.REPORTS / "holiday_week_backtest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(compact.loc[months, [f"{m}_linear_300" for m in MODELS]].round(2))


def evaluate_user_panels():
    """按用户 ID 分成四个互斥资金池；每个资金池仅用自己的历史重新拟合。"""
    ledger = pd.read_csv(_env.DATA_RAW / "user_balance_table.csv",
                         usecols=["user_id", "report_date", "total_purchase_amt", "total_redeem_amt",
                                  "transfer_amt", "consume_amt", "share_amt"])
    rates = load_history().mfd_7daily_yield
    starts = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
    holiday_starts = pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"])
    rows = []
    for panel, subset in ledger.groupby(ledger.user_id % 4):
        hist = subset.groupby("report_date").agg(purchase=("total_purchase_amt", "sum"),
            redeem=("total_redeem_amt", "sum"), transfer=("transfer_amt", "sum"),
            consume=("consume_amt", "sum"), share=("share_amt", "sum"), n_user=("user_id", "nunique"))
        hist.index = pd.to_datetime(hist.index.astype(str), format="%Y%m%d")
        hist = hist.join(rates)
        for origin in starts.union(holiday_starts):
            models = forecast_versions(hist.loc[hist.index < origin], origin)
            dates = models[BASE].index
            group = "month_start"
            if origin in holiday_starts:
                group = "holiday_days"
                dates = dates[_near_holiday(dates)]
            for name in (BASE, NEW):
                scores = proxy_scores(hist.loc[dates, TARGETS], models[name].loc[dates].round())
                rows.append({"panel": panel, "origin": origin.date(), "group": group,
                             "model": name, **scores})
    pd.DataFrame(rows).to_csv(_env.REPORTS / "holiday_week_panels.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", action="store_true", help="单独复核四个用户资金池")
    if parser.parse_args().panels:
        evaluate_user_panels()
    else:
        main()
