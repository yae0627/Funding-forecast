"""图 1：星期几 × 月份的倍率热力图。

回答的问题：**周内形状是稳定的，还是每个月都不一样？**
做法：每个月的申购/赎回各自除以"当月日均"，得到倍率（1.00 = 与当月日均持平），
      再按 星期几 × 月份 排成热力图；右侧细条是每个星期几的跨月标准差（越小越稳定）。

运行：python src/analysis/plot_weekday_month.py
输出：reports/figures/fig_weekday_month.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import common as C

WD = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def month_factor(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] / df.groupby("ym")[col].transform("mean")


def main() -> None:
    d = C.load_daily()
    d["pf"] = month_factor(d, "purchase")
    d["rf"] = month_factor(d, "redeem")

    months = sorted(d.ym.unique())
    labels = [str(m) for m in months]
    piv = {}
    for key, col in [("purchase", "pf"), ("redeem", "rf")]:
        p = d.pivot_table(index="weekday", columns="ym", values=col)
        p.columns = [str(c) for c in p.columns]
        piv[key] = p.reindex(range(7))[labels]

    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[26, 3.2], hspace=0.42, wspace=0.18)
    norm = TwoSlopeNorm(vmin=0.35, vcenter=1.0, vmax=1.65)

    for row, (key, name) in enumerate([("purchase", "申购"), ("redeem", "赎回")]):
        ax = fig.add_subplot(gs[row, 0])
        mat = piv[key].to_numpy()
        im = ax.imshow(mat, aspect="auto", cmap="coolwarm", norm=norm)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(7), WD, fontsize=9)
        ax.set_title(f"{name}：当日 / 当月日均（1.00 = 持平）", fontsize=11, loc="left")

        for i in range(7):
            for j in range(len(labels)):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4,
                        color="white" if abs(v - 1) > 0.36 else "#222222")

        cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.022)
        cb.ax.tick_params(labelsize=7)

        # 右侧：跨月稳定性
        axs = fig.add_subplot(gs[row, 1])
        sd = piv[key].std(axis=1)
        axs.barh(range(7), sd, color="#5b6b7c", height=0.62)
        axs.invert_yaxis()
        axs.set_yticks([])
        axs.set_xlim(0, max(0.16, float(sd.max()) * 1.28))
        axs.set_title("跨月标准差（越小越稳）", fontsize=8)
        axs.tick_params(labelsize=7)
        for i, v in enumerate(sd):
            axs.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=6.5)

    fig.suptitle(
        "星期几 × 月份：周内形状是否稳定（红色=高于当月日均，蓝色=低于）\n"
        "读法：同一行颜色若整年一致，说明该星期几的效应稳定，可用固定倍率做特征",
        fontsize=12.5, y=0.99)
    path = C.save(fig, "fig_weekday_month.png")
    print("saved:", path)

    # ---- 打印可引用的数字 ----
    for key, name in [("purchase", "申购"), ("redeem", "赎回")]:
        stat = pd.DataFrame({
            "平均倍率": piv[key].mean(axis=1).to_numpy(),
            "跨月标准差": piv[key].std(axis=1).to_numpy(),
            "最小": piv[key].min(axis=1).to_numpy(),
            "最大": piv[key].max(axis=1).to_numpy(),
        }, index=WD)
        print(f"\n[{name}] 星期几倍率（对当月日均）")
        print(stat.to_string(float_format=lambda v: f"{v:.3f}"))
        wk = stat.loc[WD[:5], "平均倍率"].mean()
        we = stat.loc[WD[5:], "平均倍率"].mean()
        print(f"  工作日均值 {wk:.3f} / 周末均值 {we:.3f} = {wk / we:.2f} 倍")


if __name__ == "__main__":
    main()
