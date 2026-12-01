"""图 5：结构变化（规模、人均、净流入、集中度）。

回答的问题：**序列是不是"同一个分布"？水平基准该取哪一段？增长来自拉新还是老用户加码？**
四个视角：
  A 每日活跃用户数（有记录的用户数）——平台规模
  B 人均申购（总额 / 活跃用户数）——剔除人数后的强度
  C 月度净流入（申购 - 赎回）——扩张还是流出
  D 每日 Top1% 用户贡献的申购占比——集中度是否稳定（总量是否被少数大户绑架）

运行：python src/analysis/plot_structure.py
输出：reports/figures/fig_structure.png
"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C


def top_share(daily_index: pd.DatetimeIndex, path) -> pd.Series:
    """每日 Top1% 用户贡献的申购占比（向量化）。"""
    b = pd.read_csv(path, usecols=["report_date", "total_purchase_amt"])
    b["report_date"] = pd.to_datetime(b.report_date.astype(str), format="%Y%m%d")
    b = b[b.total_purchase_amt > 0]
    b["rk"] = b.groupby("report_date").total_purchase_amt.rank(ascending=False, method="first")
    b["n"] = b.groupby("report_date").total_purchase_amt.transform("size")
    b["k"] = np.ceil(b.n * 0.01)
    top = b[b.rk <= b.k].groupby("report_date").total_purchase_amt.sum()
    tot = b.groupby("report_date").total_purchase_amt.sum()
    return (top / tot).reindex(daily_index)


def main() -> None:
    d = C.load_daily()
    d["per_capita"] = d.purchase / d.n_user / 100      # 分/人 -> 元/人
    share = top_share(pd.DatetimeIndex(d.report_date), C._env.DATA_RAW / "user_balance_table.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15, 8))

    # A 活跃用户数
    ax = axes[0, 0]
    ax.plot(d.report_date, d.n_user, lw=0.8, color="#1f6fb2", alpha=.55, label="日活跃用户数")
    ax.plot(d.report_date, d.n_user.rolling(30).mean(), lw=2, color="#0b3d62", label="30 日均线")
    ax.set_title("A 活跃用户数：持续增长（平台在扩张）", fontsize=11)
    ax.set_ylabel("人数")
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")

    # B 人均申购
    ax = axes[0, 1]
    ax.plot(d.report_date, d.per_capita, lw=0.8, color="#e08a3c", alpha=.55)
    ax.plot(d.report_date, d.per_capita.rolling(30).mean(), lw=2, color="#8a4b12")
    ax.set_title("B 人均申购（元/人/天）：人数涨、人均反而走弱", fontsize=11)
    ax.set_ylabel("元 / 人 / 天")
    ax.grid(alpha=.25, ls=":")

    # C 月度净流入
    ax = axes[1, 0]
    net = (pd.DataFrame({"report_date": d.report_date,
                         "net": d.purchase - d.redeem})
           .set_index("report_date")["net"].resample("MS").mean() / 1e6)
    colors = ["#1f6fb2" if v >= 0 else "#d1495b" for v in net]
    ax.bar(net.index, net.values, width=20, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("C 月度净流入（万元/天）：2014-06 起由正转负", fontsize=11)
    ax.set_ylabel("万元 / 天")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(axis="y", alpha=.25, ls=":")

    # D Top1% 集中度
    ax = axes[1, 1]
    ax.plot(d.report_date, share * 100, lw=0.8, color="#6a4c93", alpha=.5)
    ax.plot(d.report_date, (share * 100).rolling(30).mean(), lw=2, color="#3d2a57")
    ax.set_title("D Top1% 用户贡献的申购占比（%）：一直很高且稳定", fontsize=11)
    ax.set_ylabel("%")
    ax.set_ylim(40, 100)
    ax.grid(alpha=.25, ls=":")
    for a in (axes[1, 0], axes[1, 1]):
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("结构变化：规模在涨、人均在降、净流入转负——水平基准必须取近 3 个月",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = C.save(fig, "fig_structure.png")
    print("saved:", path)

    # ---- 数字 ----
    print(f"\n活跃用户数: 首月均值 {d.n_user.head(30).mean():.0f} -> "
          f"末月均值 {d.n_user.tail(30).mean():.0f}（x{d.n_user.tail(30).mean() / d.n_user.head(30).mean():.1f}）")
    print(f"人均申购:   首月均值 {d.per_capita.head(30).mean():.1f} -> "
          f"末月均值 {d.per_capita.tail(30).mean():.1f} 元/人/天")
    print("\n月度净流入（万元/天）:")
    print("  " + "  ".join(f"{t:%y-%m}:{v:+.0f}" for t, v in net.items()))
    print(f"\nTop1% 贡献占比: 中位 {share.median() * 100:.1f}%  "
          f"最低 {share.min() * 100:.1f}%  最高 {share.max() * 100:.1f}%")
    print(f"申购日均: 全期 {d.purchase.mean() / 1e6:.0f} 万 | "
          f"近 90 天 {d.purchase.tail(90).mean() / 1e6:.0f} 万 | "
          f"2014-02 {d[(d.report_date >= '2014-02-01') & (d.report_date < '2014-03-01')].purchase.mean() / 1e6:.0f} 万")


if __name__ == "__main__":
    main()
