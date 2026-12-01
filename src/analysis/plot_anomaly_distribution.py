"""图 4：分布与异常日。

回答的问题：
  1. 日级金额的分布是什么形状（长尾？），极端日有多极端？
  2. 异常日集中在什么时候？能不能被解释（节假日/大户操作）？

异常判定用稳健 z 分数：z = (x - 过去 28 天中位数) / (1.4826 × MAD)，
比均值/标准差更不容易被异常值本身带偏。

运行：python src/analysis/plot_anomaly_distribution.py
输出：reports/figures/fig_anomaly.png
"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

WIN = 28
THRESH = 3.0


def add_robust_z(d: pd.DataFrame, col: str) -> pd.Series:
    """稳健 z：基准只用 t-1 之前 28 天的中位数与 MAD。"""
    med = d[col].rolling(WIN, min_periods=14).median()
    mad = (d[col] - med).abs().rolling(WIN, min_periods=14).median()
    return (d[col] - med.shift(1)) / (1.4826 * mad.shift(1).replace(0, np.nan))


def main() -> None:
    d = C.load_daily()
    d["z_purchase"] = add_robust_z(d, "purchase")
    d["z_redeem"] = add_robust_z(d, "redeem")

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4))

    # A 分布
    ax = axes[0, 0]
    bins = np.linspace(0, 3.2, 41)
    ax.hist(np.log10(d.purchase / 1e6), bins=bins, color="#1f6fb2", alpha=.65, label="申购")
    ax.hist(np.log10(d.redeem / 1e6), bins=bins, color="#d1495b", alpha=.55, label="赎回")
    ax.set_xlabel("log10(万元/天)")
    ax.set_ylabel("天数")
    ax.set_title("A 日级金额分布：单峰 + 右侧长尾（申购偏度 1.13）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")

    # B 每月异常天数
    ax = axes[0, 1]
    d["ym"] = d.report_date.dt.to_period("M")
    cnt = d.assign(
        p=(d.z_purchase.abs() > THRESH),
        r=(d.z_redeem.abs() > THRESH),
    ).groupby("ym")[["p", "r"]].sum()
    x = np.arange(len(cnt))
    ax.bar(x - 0.2, cnt.p, width=0.4, color="#1f6fb2", label="申购")
    ax.bar(x + 0.2, cnt.r, width=0.4, color="#d1495b", label="赎回")
    ax.set_xticks(x, [str(i) for i in cnt.index], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("异常天数（|z|>3）")
    ax.set_title("B 异常日的时间分布：2013 下半年明显更多", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, ls=":")

    # C z 分数散点（只标出越界点）
    ax = axes[1, 0]
    for col, color, name in [("z_purchase", "#1f6fb2", "申购"), ("z_redeem", "#d1495b", "赎回")]:
        ax.scatter(d.report_date, d[col], s=7, color=color, alpha=.55, label=name)
        flag = d[d[col].abs() > THRESH]
        ax.scatter(flag.report_date, flag[col], s=26, color=color,
                   edgecolor="black", linewidth=.5, zorder=3)
    ax.axhline(THRESH, color="black", lw=0.8, ls="--", alpha=.6)
    ax.axhline(-THRESH, color="black", lw=0.8, ls="--", alpha=.6)
    ax.set_ylabel("稳健 z")
    ax.set_title("C 稳健 z 分数：越界点（圈出）需要单独解释", fontsize=11)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")
    ax.grid(alpha=.25, ls=":")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # D 偏离最大的日子
    ax = axes[1, 1]
    ax.axis("off")
    rows = []
    for col, name in [("purchase", "申购"), ("redeem", "赎回")]:
        for i in d["z_" + col].abs().nlargest(4).index:
            r = d.loc[i]
            rows.append([name, r.report_date.strftime("%Y-%m-%d"),
                         f"{r[col] / 1e6:6.0f}", f"{r['z_' + col]:+5.1f}",
                         f"周{r.weekday + 1}"])
    rows.sort(key=lambda x: -abs(float(x[3])))
    cell = [["目标", "日期", "金额(万)", "z", "星期"]] + rows[:9]
    table = ax.table(cellText=cell, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    for j in range(5):
        table[0, j].set_facecolor("#2f4b63")
        table[0, j].set_text_props(color="white")
    ax.set_title("D 偏离最大的日子（按 |z| 排序）", fontsize=11)

    fig.suptitle("分布与异常：长尾分布 + 异常集中在特定时期，说明存在可解释的结构性事件",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = C.save(fig, "fig_anomaly.png")
    print("saved:", path)

    # ---- 数字 ----
    for col, name in [("purchase", "申购"), ("redeem", "赎回")]:
        z = d["z_" + col]
        n = int((z.abs() > THRESH).sum())
        print(f"[{name}] |z|>{THRESH:.0f}: {n} 天（{n / len(d):.1%}）| 偏度 {d[col].skew():.2f} "
              f"| 峰度 {d[col].kurt():.2f}")
        top = d.nlargest(3, col)
        print("  金额最高 3 天: " + " | ".join(
            f"{r.report_date.date()}(周{r.weekday + 1}) {getattr(r, col) / 1e6:.0f}万"
            for r in top.itertuples()))
    print("\n每月异常天数（申购/赎回）:")
    print("  " + "  ".join(f"{m}:{int(p)}/{int(r)}" for m, p, r in
                           zip(cnt.index, cnt.p, cnt.r)))


if __name__ == "__main__":
    main()
