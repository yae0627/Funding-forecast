"""月初发出整段预测，在相同的 30 天、相同的全平台真值上比较。"""
from __future__ import annotations

import hashlib
import json

import common as M
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rolling_eval as R
from calendar_flow import TARGETS, forecast, load_history

OLD_RAW_SHA256 = "9e38fa525a6b952b5a9297b53b7b36755eddec4fc8f0407a668e82c745580f8e"


def legacy_forecast(history, start, window, midmonth, *, skip_previous):
    """还原阶段 4 的合成历史、第二段申购、截断动量；9 月专用的人工修正之前。"""
    dw, fw = window
    dm, fm = midmonth
    cutoff = start - pd.DateOffset(months=int(skip_previous))
    rows = dw.index[dw.report_date.dt.to_period("M") == start.to_period("M")]
    dates = pd.DatetimeIndex(dw.loc[rows, "report_date"])
    train = dw.index[dw.report_date < cutoff]
    values = {}
    for target in TARGETS:
        model = R.fit(dw, target, train, fw)
        values[target] = R.pred(dw, model, target, rows, fw)
    hist = history.loc[history.index < start, [*TARGETS, "n_user"]]
    first = pd.DataFrame({t: values[t][:15] for t in TARGETS}, index=dates[:15])
    first["n_user"] = hist.n_user.iloc[-1]
    levels = R.B.level_features(pd.concat([hist, first]), dates[14])
    second = dw.loc[rows[15:]].copy()
    R.patch(second, second.index, levels)
    model = R.fit(dm, "purchase", dm.index[dm.report_date < cutoff], fm)
    values["purchase"][15:] = R.pred(second, model, "purchase", second.index, fw)
    values["purchase"] *= np.clip(1 + dw.loc[rows[0], "p_mom7_28"], 0.95, 1.05)
    return pd.DataFrame(values, index=dates)


def plot_holdout(actual, legacy, candidate):
    M._env.use_cjk_font()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
    for ax, col, label in zip(axes, TARGETS, ["申购", "赎回"]):
        for values, name, color, style in [(actual, "实际", "#263846", "-"),
                                           (legacy, "原提交策略", "#a2795c", "--"),
                                           (candidate, "新模型", "#008170", "-")]:
            # 每折只评 30 天，补回空日期使折间连线断开。
            curve = (values[col] / 1e6).asfreq("D")
            ax.plot(curve.index, curve, style, color=color, lw=1.4, label=name)
        ax.set_ylabel(f"{label}（万元）")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncols=3, fontsize=9)
    axes[0].set_title("留出检验：月初一次预测 30 天", loc="left")
    axes[-1].set_xlim(actual.index.min(), actual.index.max())
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22, 29]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout()
    fig.savefig(M._env.FIGS / "fig_calendar_holdout.png", dpi=140)
    plt.close(fig)


def main():
    history = load_history()
    window = R.T.prep(M.load_features("window"), "coarse")
    midmonth = R.T.prep(M.load_features("midmonth"), "coarse")
    reference = legacy_forecast(history, pd.Timestamp("2014-09-01"), window, midmonth,
                                skip_previous=True).round().astype("int64")
    canonical = reference.to_csv(header=False, date_format="%Y%m%d", lineterminator="\n")
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    if digest != OLD_RAW_SHA256:
        print(f"本机重跑的旧版 CSV 与仓库哈希有差异，本次对照使用本机结果：{digest}")

    records, full_august, holdout = [], {}, []
    for start in pd.date_range("2014-03-01", "2014-08-01", freq="MS"):
        days = start.days_in_month
        dates = pd.date_range(start, periods=days)
        past = history.loc[history.index < start, TARGETS].tail(28)
        wd = past.groupby(past.index.dayofweek).median()
        weekday = pd.DataFrame(wd.loc[dates.dayofweek].to_numpy(), index=dates, columns=TARGETS)
        models = {"weekday_28": weekday,
                  "legacy_deployed": legacy_forecast(history, start, window, midmonth,
                                                     skip_previous=True),
                  "legacy_refit": legacy_forecast(history, start, window, midmonth,
                                                  skip_previous=False)}
        for version in ("fixed", "adaptive", "yield", "full"):
            models["calendar_" + version] = forecast(history, start, days, variant=version)
        actual = history.loc[dates, TARGETS]
        if start.month in (7, 8):
            holdout.append((actual.iloc[:30], models["legacy_deployed"].iloc[:30],
                            models["calendar_full"].iloc[:30]))
        for name, pred in models.items():
            records.append({"month": start.strftime("%Y-%m"), "model": name,
                            **M.platform_metrics(actual.iloc[:30], pred.iloc[:30])})
            if start.month == 8:
                full_august[name] = M.platform_metrics(actual, pred)

    df = pd.DataFrame(records)
    summary = {}
    for group, lo, hi in [("development", "2014-03", "2014-06"),
                          ("reference_four_months", "2014-05", "2014-08"),
                          ("held_out", "2014-07", "2014-08")]:
        sub = df[df.month.between(lo, hi)]
        summary[group] = sub.groupby("model").mean(numeric_only=True).to_dict("index")
    development = set(pd.date_range("2014-03-01", "2014-06-01", freq="7D"))
    development.update(pd.date_range("2014-03-01", "2014-06-01", freq="MS"))
    development.update(pd.to_datetime(["2014-03-15", "2014-04-15", "2014-05-15"]))
    growth = pd.to_datetime(["2013-12-01", "2013-12-15", "2014-01-01",
                             "2014-01-15", "2014-02-01", "2014-02-15"])
    extra = {}
    for label, origins in [("overlapping_development", sorted(development)),
                           ("early_growth_stress", growth)]:
        folds = []
        for start in origins:
            pred = forecast(history, start)
            folds.append({"origin": str(start.date()), **M.platform_metrics(history.loc[pred.index], pred)})
        extra[label] = {"records": folds,
                        "mean": pd.DataFrame(folds).mean(numeric_only=True).to_dict()}
    result = {"target": "full platform", "horizon_days": 30, "weights": M.TARGET_WEIGHTS,
              "baseline_commit": "1e27f47", "legacy_raw_sha256": digest,
              "legacy_raw_matches_archive": digest == OLD_RAW_SHA256,
              "records": records, "summary": summary, "august_31_days": full_august,
              "additional_origins": extra}
    path = M._env.REPORTS / "calendar_backtest.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_holdout(*(pd.concat(parts) for parts in zip(*holdout)))
    print(df.pivot(index="month", columns="model", values="weighted").round(4).to_string())
    print(f"\n已写出 {path}")


if __name__ == "__main__":
    main()
