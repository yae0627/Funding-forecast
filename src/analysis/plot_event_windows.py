"""图 2：节假日事件窗口（T-7 ~ T+7）。

回答的问题：**节假日前后，申赎到底怎么变？节前是抢购还是撤离？节后是否反弹？**
做法：把每个节日的"节前第 30~8 天"日均作为基准 1.00，
      画 T-7 ~ T+7 每天相对基准的倍率；灰色区间是放假日期。

运行：python src/analysis/plot_event_windows.py
输出：reports/figures/fig_event_windows.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

# (名称, 放假首日, 放假末日, 一句话备注)
EVENTS = [
    ("春节 2014", "2014-01-31", "2014-02-06", "节前抢购，节中冰点"),
    ("国庆 2013", "2013-10-01", "2013-10-07", "节前走弱，节后首日反弹"),
    ("五一 2014", "2014-05-01", "2014-05-03", "短假，效应温和"),
    ("中秋 2013", "2013-09-19", "2013-09-21", "尾部与国庆前重叠"),
    ("元旦 2014", "2014-01-01", "2014-01-01", "仅 1 天，样本最弱"),
]
REL = list(range(-7, 8))


def event_curve(d: pd.DataFrame, start: str, end: str, col: str) -> pd.Series:
    """以相对日（-7..7）为索引的倍率；基准 = 节前第 30~8 天日均。"""
    t0 = pd.Timestamp(start)
    base = d.loc[t0 - pd.Timedelta(days=30): t0 - pd.Timedelta(days=8), col].mean()
    idx = [t0 + pd.Timedelta(days=k) for k in REL]
    return pd.Series((d.reindex(idx)[col] / base).to_numpy(), index=REL)


def main() -> None:
    d = C.load_daily().set_index("report_date")

    curves = {}
    for label, start, end, _note in EVENTS:
        curves[label] = {
            "purchase": event_curve(d, start, end, "purchase"),
            "redeem": event_curve(d, start, end, "redeem"),
            "len": (pd.Timestamp(end) - pd.Timestamp(start)).days + 1,
        }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0), sharex=True, sharey=True)
    notes = {e[0]: e[3] for e in EVENTS}
    panels = [e[0] for e in EVENTS] + ["五个节日平均"]

    for ax, name in zip(axes.ravel(), panels):
        if name in curves:
            sub = {k: curves[name][k] for k in ("purchase", "redeem")}
            span = (0, curves[name]["len"] - 1)
            title = f"{name}　{notes[name]}"
        else:
            sub = {}
            for k in ("purchase", "redeem"):
                mat = np.vstack([curves[key][k].to_numpy() for key in curves])
                sub[k] = pd.Series(np.nanmean(mat, axis=0), index=REL)
                sub[k + "_sd"] = pd.Series(np.nanstd(mat, axis=0), index=REL)
            span = None
            title = "五个节日平均（各节日倍率的算术平均）"

        ax.axhline(1.0, color="black", lw=0.9, ls="--", alpha=.6)
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        if span:
            ax.axvspan(span[0] - 0.5, span[1] + 0.5, color="gray", alpha=.13)

        ax.plot(REL, sub["purchase"], "-o", ms=3.2, lw=1.6, color="#1f6fb2", label="申购")
        ax.plot(REL, sub["redeem"], "-s", ms=3.0, lw=1.6, color="#d1495b", label="赎回")
        if span is None:
            for k, color in [("purchase", "#1f6fb2"), ("redeem", "#d1495b")]:
                m, sd = sub[k].to_numpy(), sub[k + "_sd"].to_numpy()
                ax.fill_between(REL, m - sd, m + sd, color=color, alpha=.15, lw=0)

        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.25, ls=":")
        ax.set_xticks([-7, -4, -2, 0, 2, 4, 7])
        ax.set_ylim(-0.05, 3.25)

    for ax in axes[1]:
        ax.set_xlabel("相对放假首日的天数（0 = 放假第一天）")
    for ax in axes[:, 0]:
        ax.set_ylabel("相对节前基准的倍率")
    axes[0, 0].legend(fontsize=9, loc="upper left")

    fig.suptitle(
        "节假日事件窗口：节前抢购、节中冰点、节后反弹（基准 = 节前第 30~8 天日均）",
        fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = C.save(fig, "fig_event_windows.png")
    print("saved:", path)

    # ---- 打印可引用的数字 ----
    rows = []
    for label, _s, _e, _n in EVENTS:
        p, r = curves[label]["purchase"], curves[label]["redeem"]
        n = curves[label]["len"]
        rows.append({
            "节日": label, "放假天数": n,
            "节前3天(申购)": p.loc[-3:-1].mean(),
            "节中(申购)": p.loc[0:min(n - 1, 6)].mean(),
            "节后第1天(申购)": p.loc[n],
            "节前3天(赎回)": r.loc[-3:-1].mean(),
            "节中(赎回)": r.loc[0:min(n - 1, 6)].mean(),
        })
    tbl = pd.DataFrame(rows).set_index("节日")
    print("\n各节日倍率（1.00 = 节前基准）")
    print(tbl.to_string(float_format=lambda v: f"{v:.2f}"))

    avg = pd.DataFrame({
        "申购": np.nanmean([curves[k]["purchase"].to_numpy() for k in curves], axis=0),
        "赎回": np.nanmean([curves[k]["redeem"].to_numpy() for k in curves], axis=0),
    }, index=REL).T
    print("\n五个节日平均曲线")
    print(avg.to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
