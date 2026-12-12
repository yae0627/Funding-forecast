"""按相同预测起点对照 135 分、131 分和本轮模型。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import pandas as pd
from models.calendar_flow import TARGETS, load_history
from models.cashflow_profile import forecast_versions
from models.evaluate_score import digest, proxy_scores
from models.score_flow import _near_holiday

BEST = "stage10_online135"
LAST = "stage12_online131"
CANDIDATE = "candidate"
MODELS = (BEST, LAST, CANDIDATE)
MONTHS = pd.date_range("2014-03-01", "2014-08-01", freq="MS")
BREAKS = pd.to_datetime(["2014-03-24", "2014-04-18", "2014-05-15"])
DAILY = pd.date_range("2013-12-01", "2014-08-02")
GROUPS = {
    "april_august": MONTHS[1:], "month_starts": MONTHS, "july_august": MONTHS[-2:],
    "short_holiday_days": BREAKS, "quarter_months": pd.to_datetime(["2013-12-01", "2014-03-01", "2014-06-01"]),
    "july_offsets": pd.date_range("2014-07-01", "2014-08-02"),
    "daily": DAILY, "previous_september": pd.to_datetime(["2013-09-01", "2013-09-09", "2013-09-16"]),
}


def evaluate(history, origins):
    rows = []
    for start in origins:
        preds = forecast_versions(history.loc[history.index < start], start)
        dates = preds[BEST].index
        slices = {"all": dates}
        if start in BREAKS:
            slices["short_holiday_days"] = dates[_near_holiday(dates)]
        for subset, idx in slices.items():
            actual = history.loc[idx, TARGETS]
            for name in MODELS:
                scores = proxy_scores(actual, preds[name].loc[idx].round())
                rows.append({"origin": start, "subset": subset, "model": name, "days": len(idx), **scores})
    return pd.DataFrame(rows)


def summarize(rows):
    table = rows.drop(columns=["origin", "subset", "days"]).groupby("model").mean()
    linear = rows.pivot(index="origin", columns="model", values="linear_300")
    changes = {}
    for name in (BEST, LAST):
        delta = linear[CANDIDATE] - linear[name]
        changes[name] = {"mean_delta": float(delta.mean()), "min_delta": float(delta.min()),
                         "min_origin": str(delta.idxmin().date()), "max_delta": float(delta.max()),
                         "improved": int((delta > 1e-8).sum()), "ties": int((delta.abs() <= 1e-8).sum()),
                         "regressed": int((delta < -1e-8).sum())}
    return {"origins": len(linear), "days_per_origin": int(rows.days.iloc[0]),
            "scores": table.to_dict("index"), "comparison": changes}


def main():
    history = load_history()
    submitted = forecast_versions(history, "2014-09-01")
    hashes = {name: digest(submitted[name]) for name in MODELS}
    if hashes[BEST] != "4af5e7906cc1adef28a6579e728fb2b8206af50a87c36fcfe3a898313fb5abcb":
        raise ValueError("135 分基线未能匹配归档文件")
    if hashes[LAST] != "c9e4d739a637f2d98b789f3d3e82ac246be129f8f0da9dfe796e75872a5d9de3":
        raise ValueError("131 分基线未能匹配归档文件")
    rows = evaluate(history, DAILY.union(GROUPS["previous_september"]))
    full = rows[rows.subset == "all"]
    daily = full[full.origin.isin(DAILY)].pivot(index="origin", columns="model",
                                              values=["linear_300", "quadratic_300", "weighted"])
    daily.columns = [f"{name}_{metric}" for metric, name in daily.columns]
    daily.to_csv(_env.REPORTS / "profile_daily.csv", float_format="%.8f")
    results = {}
    for group, dates in GROUPS.items():
        subset = group if group == "short_holiday_days" else "all"
        results[group] = summarize(rows[(rows.subset == subset) & rows.origin.isin(dates)])
    report = {
        "online_scores": {BEST: 135, LAST: 131, CANDIDATE: 120},
        "source": "Tianchi scores reported by the user for 781b276, e776a61 and 8e1375d.",
        "csv_sha256_lf": hashes,
        "validation": "All dates are historical diagnostics. April-August and prior submissions informed "
                      "model selection. Overlapping windows reuse outcomes. Both scoring curves are proxies.",
        "origins": {k: [str(o.date()) for o in v] for k, v in GROUPS.items() if k != "daily"},
        "summary": results,
    }
    path = _env.REPORTS / "profile_backtest.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(daily.loc[MONTHS, [f"{m}_linear_300" for m in MODELS]].round(2))


def user_check():
    """按固定随机种子重抽用户，检验个别账户是否主导了差异。"""
    import numpy as np
    records = pd.read_csv(_env.DATA_RAW / "user_balance_table.csv",
                          usecols=["user_id", "report_date", "total_purchase_amt", "total_redeem_amt",
                                   "consume_amt", "transfer_amt"])
    codes, users = pd.factorize(records.user_id)
    rates = load_history().mfd_7daily_yield
    frames = []
    for seed in (1, 7, 11):
        half = np.random.default_rng(seed).random(len(users)) > .5
        for group, data in records.groupby(half[codes]):
            daily = data.groupby("report_date").agg(purchase=("total_purchase_amt", "sum"),
                                                     redeem=("total_redeem_amt", "sum"),
                                                     consume=("consume_amt", "sum"),
                                                     transfer=("transfer_amt", "sum"))
            daily.index = pd.to_datetime(daily.index.astype(str), format="%Y%m%d")
            scores = evaluate(daily.join(rates), MONTHS[1:].union(BREAKS))
            scores = scores[(scores.subset != "all") | scores.origin.isin(MONTHS)]
            frames.append(scores.assign(seed=seed, panel=int(group)))
    results = pd.concat(frames, ignore_index=True)
    cols = ["seed", "panel", "origin", "subset", "model", "linear_300", "quadratic_300", "weighted"]
    results[cols].to_csv(_env.REPORTS / "profile_panels.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", action="store_true", help="额外运行按用户划分的稳定性检验")
    if parser.parse_args().panels:
        user_check()
    else:
        main()
