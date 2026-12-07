"""阶段 6：原始数据的字段分析（时间特征 + 两张市场表）。

目的：不为了"喂给树模型"而做特征，而是先把**字段本身的行为**看清楚：
  - 每个字段的粒度（日历日 / 交易日）、缺失模式、自相关
  - 字段之间、字段与目标之间的关系是"同期"还是"领先"
  - 节假日的特殊行为（收益是否累积到节后）
这些结论决定：重新做深度模型时，哪些字段能作为输入通道、要不要滞后、怎么对齐。

跳过：user_profile_table（静态画像，日级总量任务里无自由度）。

运行：python src/analysis/market_fields.py
输出：reports/figures/fig_market_fields.png、fig_market_ccf.png
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common as C  # noqa: E402  analysis/common.py：路径、字体、日级表

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOLIDAYS = [
    ("2013-09-19", "2013-09-21"), ("2013-10-01", "2013-10-07"),
    ("2014-01-01", "2014-01-01"), ("2014-01-31", "2014-02-06"),
    ("2014-04-05", "2014-04-07"), ("2014-05-01", "2014-05-03"),
    ("2014-05-31", "2014-06-02"), ("2014-09-06", "2014-09-08"),
]
TENORS = ["Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M",
          "Interest_3_M", "Interest_6_M", "Interest_9_M", "Interest_1_Y"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = C._env.DATA_RAW
    daily = pd.read_csv(C._env.PROCESSED / "daily.csv", parse_dates=["report_date"]).set_index("report_date")
    yld = pd.read_csv(raw / "mfd_day_share_interest.csv")
    yld["mfd_date"] = pd.to_datetime(yld.mfd_date.astype(str), format="%Y%m%d")
    sh = pd.read_csv(raw / "mfd_bank_shibor.csv")
    sh["mfd_date"] = pd.to_datetime(sh.mfd_date.astype(str), format="%Y%m%d")
    return daily, yld.set_index("mfd_date"), sh.set_index("mfd_date")


def ccf(x: pd.Series, y: pd.Series, lags=range(-10, 11)) -> pd.Series:
    """x 领先 y 的正滞后相关（lag>0 表示 x 领先）。"""
    out = {}
    for L in lags:
        out[L] = x.corr(y.shift(-L))
    return pd.Series(out)


def main() -> None:
    daily, yld, sh = load()
    C._env.use_cjk_font()

    # ---------------- 基本字段信息 ----------------
    print("=" * 78)
    print("1. 字段粒度与缺失")
    print("=" * 78)
    print(f"收益率表 : {len(yld)} 行, {yld.index.min().date()} ~ {yld.index.max().date()}"
          f"（日历日全覆盖={len(yld) == (yld.index.max() - yld.index.min()).days + 1}）")
    span = pd.date_range(sh.index.min(), sh.index.max())
    miss = span.difference(sh.index)
    wd = pd.Series(miss.dayofweek).value_counts().sort_index()
    print(f"Shibor   : {len(sh)} 行, {sh.index.min().date()} ~ {sh.index.max().date()}"
          f"，区间内缺 {len(miss)} 天")
    print("  缺失日的星期分布: " + ", ".join(f"周{k + 1}:{v}" for k, v in wd.items()))
    holiday_days = set()
    for s, e in HOLIDAYS:
        holiday_days |= set(pd.date_range(s, e))
    miss_in_holiday = sum(1 for d in miss if d in holiday_days)
    print(f"  缺失日中落在法定假期的: {miss_in_holiday} 天；"
          f"周末: {sum(1 for d in miss if d.dayofweek >= 5)} 天")
    print(f"  → 结论：Shibor 是**交易日**序列，缺失是结构性的，不是随机缺失")

    # ---------------- 图 1：市场字段本身 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))

    ax = axes[0, 0]
    ax.plot(yld.index, yld.mfd_daily_yield, lw=0.8, color="#1f6fb2", alpha=.6, label="万份收益")
    ax.plot(yld.index, yld.mfd_daily_yield.rolling(30).mean(), lw=2, color="#0b3d62",
            label="30 日均线")
    ax2 = ax.twinx()
    ax2.plot(yld.index, yld.mfd_7daily_yield, lw=0.9, color="#d1495b", alpha=.55)
    ax2.set_ylabel("七日年化（%）", color="#d1495b")
    ax.set_ylabel("万份收益（元）")
    ax.set_title("A 余额宝收益：从 6% 区间降到 4% 区间", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=.25, ls=":")

    ax = axes[0, 1]
    for t in TENORS:
        ax.plot(sh.index, sh[t], lw=0.9, alpha=.75, label=t.replace("Interest_", ""))
    ax.set_title("B Shibor 八个期限：水平走势", fontsize=11)
    ax.set_ylabel("%")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.25, ls=":")

    ax = axes[1, 0]
    cnt = miss.to_series().dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
    ax.bar([f"周{i + 1}" for i in range(7)], cnt.values, color="#5b6b7c")
    for i, v in enumerate(cnt.values):
        ax.text(i, v + 1, str(v), ha="center", fontsize=9)
    ax.set_title(f"C Shibor 缺失 {len(miss)} 天：全部落在周末/假期", fontsize=11)
    ax.set_ylabel("缺失天数")
    ax.grid(axis="y", alpha=.25, ls=":")

    ax = axes[1, 1]
    cm = sh[TENORS].corr()
    im = ax.imshow(cm, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(8), [t.replace("Interest_", "") for t in TENORS], rotation=45, fontsize=8)
    ax.set_yticks(range(8), [t.replace("Interest_", "") for t in TENORS], fontsize=8)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(cm.iloc[i, j]) > .6 else "#222")
    ax.set_title("D 八个期限的相关：相邻高、两端低（曲线会变形）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.02)

    fig.suptitle("两张市场表的字段体检：粒度、缺失、趋势与共线", fontsize=13, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .96))
    p1 = C._env.FIGS / "fig_market_fields.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    print(f"\n图 1 已写出 {p1}")

    # ---------------- 图 2：与申赎的关系 ----------------
    merged = daily.join(yld, how="left")
    sh_daily = sh[TENORS].reindex(daily.index).ffill()
    merged = merged.join(sh_daily, how="left")

    fig, axes = plt.subplots(2, 2, figsize=(15, 8))

    ax = axes[0, 0]
    d_y = merged.mfd_daily_yield.diff()
    for col, color, name in [("purchase", "#1f6fb2", "申购"), ("redeem", "#d1495b", "赎回")]:
        cc = ccf(d_y, merged[col].pct_change())
        ax.plot(cc.index, cc.values, "-o", ms=3, lw=1.4, color=color, label=name)
    ax.axvline(0, color="gray", lw=.8, ls=":")
    ax.axhline(0, color="gray", lw=.8, ls=":")
    ax.set_title("A Δ万份收益 与 Δ申赎 的交叉相关（lag>0 = 收益领先）", fontsize=10.5)
    ax.set_xlabel("滞后（天）")
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")

    ax = axes[0, 1]
    d_r = merged.Interest_1_M.pct_change()
    for col, color, name in [("purchase", "#1f6fb2", "申购"), ("redeem", "#d1495b", "赎回")]:
        cc = ccf(d_r, merged[col].pct_change())
        ax.plot(cc.index, cc.values, "-o", ms=3, lw=1.4, color=color, label=name)
    ax.axvline(0, color="gray", lw=.8, ls=":")
    ax.axhline(0, color="gray", lw=.8, ls=":")
    ax.set_title("B ΔShibor(1M) 与 Δ申赎 的交叉相关", fontsize=10.5)
    ax.set_xlabel("滞后（天）")
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")

    # C：节后首日收益 vs 节前 7 天——是不是真的"跳升"？
    ax = axes[1, 0]
    labels, ratios = [], []
    for s, e in HOLIDAYS:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        post = e + pd.Timedelta(days=1)
        if post > yld.index.max():
            continue
        pre = yld.loc[s - pd.Timedelta(days=7): s - pd.Timedelta(days=1),
                      "mfd_daily_yield"].median()
        labels.append(s.strftime("%m-%d"))
        ratios.append(float(yld.loc[post, "mfd_daily_yield"] / pre))
    ax.bar(range(len(ratios)), ratios, color="#8fb8d8")
    ax.axhline(1.0, color="black", lw=.8, ls="--")
    for i, v in enumerate(ratios):
        ax.text(i, v + .002, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=8)
    ax.set_ylim(0.9, max(1.15, max(ratios) + .03))
    ax.set_ylabel("节后首日 / 节前 7 天中位数")
    ax.set_title("C 节后首日并非普遍跳升：只有 2013 国庆 1.11，其余≈1.00", fontsize=10.5)
    ax.grid(axis="y", alpha=.25, ls=":")

    # D：收益与 Shibor 的关系（水平 vs 差分）
    ax = axes[1, 1]
    ok = merged[["mfd_daily_yield", "Interest_1_M"]].dropna()
    r_lv = ok.Interest_1_M.corr(ok.mfd_daily_yield)
    r_df = ok.Interest_1_M.diff().corr(ok.mfd_daily_yield.diff())
    ax.scatter(ok.Interest_1_M, ok.mfd_daily_yield, s=8, alpha=.45, color="#6a4c93")
    ax.set_xlabel("Shibor 1M（%）")
    ax.set_ylabel("万份收益（元）")
    ax.set_title(f"D 收益 vs Shibor(1M)：水平 {r_lv:.2f}，差分 {r_df:.2f}"
                 "（水平相关来自共同趋势）", fontsize=10.5)
    ax.grid(alpha=.25, ls=":")

    fig.suptitle("市场字段与申赎的关系：同期相关为主、节后无系统性跳升", fontsize=13, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .96))
    p2 = C._env.FIGS / "fig_market_ccf.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    print(f"图 2 已写出 {p2}")

    # ---------------- 数字汇总 ----------------
    print("\n" + "=" * 78)
    print("2. 自相关与领先性")
    print("=" * 78)
    print(f"  万份收益 lag1 自相关 {yld.mfd_daily_yield.autocorr(1):.3f} | "
          f"Shibor(1M) lag1 {sh.Interest_1_M.dropna().autocorr(1):.3f}")
    for label, x in [("Δ收益", merged.mfd_daily_yield.diff()),
                     ("ΔShibor(1M)", merged.Interest_1_M.diff())]:
        for col in ("purchase", "redeem"):
            cc = ccf(x, merged[col].pct_change())
            best = cc.abs().idxmax()
            print(f"  {label} vs Δ{col}: 同期 {cc.loc[0]:+.3f} | 峰值 {cc.loc[best]:+.3f} (lag {best:+d})")


if __name__ == "__main__":
    main()
