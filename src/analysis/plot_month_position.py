"""图 3：月内位置效应（月初 / 月末）。

回答的问题：**每个月里的"第几天"有没有系统性高低？月末考核、发薪日能否被看见？**
两种对齐方式：
  - 按"当月第几天"（1~31）：不同月份长度不同，29~31 号样本少；
  - 按"距月末还有几天"（0 = 当月最后一天）：更稳，能把 28/29/30/31 天的月份对齐。

两条曲线：
  - 实线：原始倍率（当日 ÷ 当月日均）；
  - 虚线：**去掉星期效应后**的倍率（先除以该星期几的平均倍率），用来排除"26 号恰好多是工作日"这种混杂。

运行：python src/analysis/plot_month_position.py
输出：reports/figures/fig_month_position.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C


def main() -> None:
    d = C.load_daily()
    d["dom"] = d.report_date.dt.day
    d["dte"] = (d.report_date.dt.to_period("M").dt.end_time.dt.normalize()
                - d.report_date).dt.days  # 距月末天数，0 = 最后一天

    for col in ("purchase", "redeem"):
        f = d[col] / d.groupby("ym")[col].transform("mean")
        d[col + "_f"] = f
        wf = f.groupby(d.weekday).transform("mean")
        d[col + "_adj"] = f / wf      # 去掉星期效应

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 7.8))
    colors = {"purchase": "#1f6fb2", "redeem": "#d1495b"}
    names = {"purchase": "申购", "redeem": "赎回"}

    for row, key in enumerate(["purchase", "redeem"]):
        for col_idx, (xcol, xlabel) in enumerate([("dom", "当月第几天"),
                                                  ("dte", "距月末天数（0 = 最后一天）")]):
            ax = axes[row, col_idx]
            g = d.groupby(xcol)[[key + "_f", key + "_adj"]].agg(
                ["mean", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
            idx = g.index if xcol == "dom" else g.index[g.index <= 14]
            raw_mean = g[(key + "_f", "mean")].loc[idx]
            adj_mean = g[(key + "_adj", "mean")].loc[idx]
            q25 = g[(key + "_f", "<lambda_0>")].loc[idx]
            q75 = g[(key + "_f", "<lambda_1>")].loc[idx]

            ax.fill_between(idx, q25, q75, color=colors[key], alpha=.16, lw=0,
                            label="25%~75% 分位")
            ax.plot(idx, raw_mean, "-o", ms=3, lw=1.6, color=colors[key], label="原始倍率")
            ax.plot(idx, adj_mean, "--", lw=1.3, color="#333333", alpha=.8,
                    label="去掉星期效应后")
            ax.axhline(1.0, color="black", lw=0.8, ls=":", alpha=.6)

            if xcol == "dte":
                ax.invert_xaxis()
            else:
                ax.set_xticks(range(1, 32, 2))
            ax.set_xlabel(xlabel)
            if col_idx == 0:
                ax.set_ylabel("倍率（对当月日均）")
            ax.set_title(f"{names[key]}：按「{xlabel.split('（')[0]}」", fontsize=11)
            ax.grid(alpha=.25, ls=":")
            if row == 0 and col_idx == 0:
                ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("月内位置效应：申购基本平坦；赎回呈「月初低、月末高」", fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = C.save(fig, "fig_month_position.png")
    print("saved:", path)

    # ---- 可引用的数字 ----
    for key in ("purchase", "redeem"):
        g = d.groupby("dom")[key + "_f"].mean()
        ga = d.groupby("dom")[key + "_adj"].mean()
        g2 = d.groupby("dte")[key + "_adj"].mean()
        print(f"\n[{names[key]}] 当月第几天（原始倍率 / 去星期效应）")
        print("  1 日  " + f"{g.get(1):.2f} / {ga.get(1):.2f}")
        print("  25~28 日 " + "  ".join(f"{g.get(i):.2f}/{ga.get(i):.2f}" for i in (25, 26, 27, 28)))
        print(f"  最高 {g.idxmax()} 日 {g.max():.2f} | 最低 {g.idxmin()} 日 {g.min():.2f}")
        print(f"  距月末 0~4 天（去星期）: "
              + "  ".join(f"{g2.get(i, np.nan):.2f}" for i in range(0, 5)))
        print(f"  月首 1~3 天均值（去星期）: {ga.loc[[1, 2, 3]].mean():.2f} | "
              f"月末 3 天均值（去星期）: {g2.loc[[0, 1, 2]].mean():.2f}")


if __name__ == "__main__":
    main()
