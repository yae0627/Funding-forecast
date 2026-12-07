"""阶段 6：深度模型的输入面板（通道清单 + 数据管道 + 校验）。

只做三件事：**构造通道、校验因果性、可视化检查**。不训练模型。

设计原则（来自阶段 6 的字段分析）：
  1. 通道按信息强度分层，宁少勿多；
  2. 目标派生通道一律 **shift(1) 后再 rolling**，保证因果；
  3. 日历通道只依赖日期，天然"未来已知"；
  4. 市场表只保留 2 个状态量（期限利差、收益率 30 天变化），不再塞 8 条 Shibor。

运行：python src/deep/panel.py
输出：data/processed/deep_panel.csv、reports/figures/fig_deep_panel.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "analysis"))

import common as C  # noqa: E402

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
START, END = pd.Timestamp("2013-07-01"), pd.Timestamp("2014-09-30")
WARMUP = 56

CHANNELS = [
    # (列名, 分组, 是否因果, 未来是否可得, 说明)
    ("purchase", "目标", True, False, "当日申购总额（分）"),
    ("redeem", "目标", True, False, "当日赎回总额（分）"),
    ("p_rel28", "形状", True, False, "申购 / 近 28 日均值（shift1）"),
    ("r_rel28", "形状", True, False, "赎回 / 近 28 日均值（shift1）"),
    ("p_wd_rel", "形状", True, False, "申购 / 近 4 个同星期几中位数（shift1）"),
    ("r_wd_rel", "形状", True, False, "赎回 / 近 4 个同星期几中位数（shift1）"),
    ("net_ratio", "形状", True, False, "log(赎回/申购)，资金净流出强度"),
    ("log_user", "规模", True, False, "log(1+活跃用户数)"),
    ("wd_sin", "日历", True, True, "星期几的正弦编码"),
    ("wd_cos", "日历", True, True, "星期几的余弦编码"),
    ("is_weekend", "日历", True, True, "是否周末"),
    ("dte_norm", "日历", True, True, "距月末天数 / 30"),
    ("ph_pre3", "日历", True, True, "是否节前 3 天"),
    ("ph_during", "日历", True, True, "是否假期中"),
    ("ph_post", "日历", True, True, "是否节后 7 天内"),
    ("term_spread", "市场", True, False, "(1Y − O/N) / 10，期限利差"),
    ("yield_chg30", "市场", True, False, "万份收益 30 天相对变化（ffill）"),
]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = C._env.DATA_RAW
    daily = pd.read_csv(C._env.PROCESSED / "daily.csv",
                        parse_dates=["report_date"]).set_index("report_date")
    yld = pd.read_csv(raw / "mfd_day_share_interest.csv")
    yld["d"] = pd.to_datetime(yld.mfd_date.astype(str), format="%Y%m%d")
    yld = yld.set_index("d")[["mfd_daily_yield"]]
    sh = pd.read_csv(raw / "mfd_bank_shibor.csv")
    sh["d"] = pd.to_datetime(sh.mfd_date.astype(str), format="%Y%m%d")
    sh = sh.set_index("d")[["Interest_O_N", "Interest_1_Y"]]
    return daily, yld, sh


def build_panel() -> pd.DataFrame:
    daily, yld, sh = load_raw()
    idx = pd.date_range(START, END, freq="D")
    df = pd.DataFrame(index=idx)

    # ---- 目标 ----
    df["purchase"] = daily.purchase.reindex(idx)
    df["redeem"] = daily.redeem.reindex(idx)
    df["n_user"] = daily.n_user.reindex(idx)

    # ---- 形状通道（全部因果：先 shift(1) 再 rolling）----
    for col, short in (("purchase", "p"), ("redeem", "r")):
        s = df[col]
        base = s.shift(1).rolling(28, min_periods=14).mean()
        df[f"{short}_rel28"] = s / base
        # 同星期几：按 weekday 分组，在组内做 shift(1) 后取最近 4 个的中位数
        wd_key = pd.Series(idx.dayofweek, index=idx)
        wd_med = s.groupby(wd_key).transform(
            lambda x: x.shift(1).rolling(4, min_periods=1).median())
        df[f"{short}_wd_rel"] = s / wd_med
    df["net_ratio"] = np.log(df.redeem / df.purchase)

    # ---- 规模 ----
    df["log_user"] = np.log1p(df.n_user)

    # ---- 日历（只依赖日期，未来已知）----
    df["wd_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["wd_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(float)
    month_end = idx.to_period("M").to_timestamp(how="end").normalize()
    df["dte_norm"] = (month_end - idx).days / 30.0
    df["ph_pre3"] = 0.0
    df["ph_during"] = 0.0
    df["ph_post"] = 0.0
    for s, e in HOLIDAYS:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        df.loc[(idx >= s) & (idx <= e), "ph_during"] = 1.0
        df.loc[(idx >= s - pd.Timedelta(days=3)) & (idx < s), "ph_pre3"] = 1.0
        df.loc[(idx > e) & (idx <= e + pd.Timedelta(days=7)), "ph_post"] = 1.0

    # ---- 市场（交易日 → 日历日 ffill；9 月为外推）----
    y = yld.mfd_daily_yield.reindex(idx).ffill()
    sp = (sh.Interest_1_Y - sh.Interest_O_N).reindex(idx).ffill() / 10.0
    df["term_spread"] = sp
    df["yield_chg30"] = y / y.shift(30) - 1

    return df


def validate(df: pd.DataFrame) -> dict:
    checks = {}
    checks["channel_count"] = len(CHANNELS)
    checks["全通道存在"] = all(name in df.columns for name, *_ in CHANNELS)
    # 目标派生通道只在有真实值的区间内检查（9 月是预测期，目标未知）
    body = df.loc[(df.index >= START + pd.Timedelta(days=WARMUP))
                  & (df.index <= pd.Timestamp("2014-08-31"))]
    checks["预热期后无 NaN（≤8/31）"] = bool(
        body[[c[0] for c in CHANNELS]].notna().all().all())

    # 因果性抽查：p_rel28 在 t 时刻 = 用 t-1 及以前的 28 天算
    t = pd.Timestamp("2014-08-15")
    raw = df.purchase
    manual = raw.loc[t] / raw.loc[:t - pd.Timedelta(days=1)].tail(28).mean()
    checks["因果性抽查（p_rel28）"] = bool(abs(manual - df.loc[t, "p_rel28"]) < 1e-9)

    # 未来已知通道在 9 月必须有值
    sep = df.loc["2014-09-01":"2014-09-30"]
    cal = ["wd_sin", "wd_cos", "is_weekend", "dte_norm", "ph_pre3", "ph_during", "ph_post"]
    checks["日历通道覆盖 9 月"] = bool(sep[cal].notna().all().all())
    return checks


def main() -> None:
    df = build_panel()
    checks = validate(df)
    print("=" * 70)
    print("面板校验")
    print("=" * 70)
    for k, v in checks.items():
        print(f"  {k}: {v}")

    cols = [c[0] for c in CHANNELS]
    out = df[cols].copy()
    path = C._env.PROCESSED / "deep_panel.csv"
    out.to_csv(path, encoding="utf-8")
    print(f"\n面板已写出 {path}（{len(out)} 行 × {len(cols)} 通道）")

    # ---------------- 统计 ----------------
    print("\n通道统计（2013-09-01 之后）")
    body = out.loc["2013-09-01":"2014-08-31"]
    stat = pd.DataFrame({
        "均值": body.mean(), "标准差": body.std(),
        "最小": body.min(), "最大": body.max(),
        "与申购同期相关": [body[c].corr(body.purchase) for c in cols],
    }).round(3)
    print(stat.to_string())

    # ---------------- 可视化 ----------------
    C._env.use_cjk_font()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6))

    # A 全通道标准化热力图
    ax = axes[0, 0]
    z = (body[cols] - body[cols].mean()) / body[cols].std()
    im = ax.imshow(z.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
                   extent=[0, len(z), len(cols), 0])
    ax.set_yticks(np.arange(len(cols)) + .5, cols, fontsize=7)
    ax.set_xticks(np.linspace(0, len(z), 6).astype(int))
    ax.set_xticklabels([body.index[i].strftime("%y-%m") for i in
                        np.linspace(0, len(z) - 1, 6).astype(int)], fontsize=8)
    ax.set_title("A 17 个通道的标准化视图（红高蓝低）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.01)

    # B 目标与形状通道（8 月放大）
    ax = axes[0, 1]
    aug = body.loc["2014-08-01":"2014-08-31"]
    ax.plot(aug.index, aug.p_rel28, "-o", ms=3, lw=1.2, label="p_rel28")
    ax.plot(aug.index, aug.r_rel28, "-s", ms=2.6, lw=1.1, label="r_rel28")
    ax.plot(aug.index, aug.p_wd_rel, "--", lw=1.2, label="p_wd_rel")
    ax.axhline(1, color="black", lw=.8, ls=":")
    ax.set_title("B 相对水平通道：把'水平'剥掉后的形状", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=.25, ls=":")
    ax.tick_params(axis="x", rotation=45)

    # C 与目标的同期相关
    ax = axes[1, 0]
    corr = body[cols].corr()["purchase"].drop(["purchase"])
    order = corr.reindex(corr.abs().sort_values().index)
    ax.barh(range(len(order)), order.values, color="#5b8db8")
    ax.set_yticks(range(len(order)), order.index, fontsize=8)
    ax.axvline(0, color="black", lw=.8)
    ax.set_title("C 各通道与申购的同期相关（含目标派生通道，天然高）", fontsize=10.5)
    ax.grid(axis="x", alpha=.25, ls=":")

    # D 9 月的日历通道
    ax = axes[1, 1]
    sep = out.loc["2014-09-01":"2014-09-30"]
    ax.step(sep.index, sep.dte_norm, where="mid", label="dte_norm", lw=1.3)
    ax.step(sep.index, sep.is_weekend, where="mid", label="is_weekend", lw=1.2)
    ax.step(sep.index, sep.ph_during, where="mid", label="ph_during（中秋）", lw=1.6)
    ax.step(sep.index, sep.ph_pre3, where="mid", label="ph_pre3（国庆前）", lw=1.4)
    ax.set_title("D 9 月的日历通道：完全已知，可直接作为未来条件", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.25, ls=":")
    ax.tick_params(axis="x", rotation=45)

    fig.suptitle("深度模型输入面板：17 通道 × 427 天（目标派生通道全部因果）", fontsize=13, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig_path = C._env.FIGS / "fig_deep_panel.png"
    fig.savefig(fig_path, dpi=130)
    print(f"图已写出 {fig_path}")

    (C._env.REPORTS / "deep_panel_check.json").write_text(
        json.dumps({"checks": checks, "n_rows": len(out), "n_channels": len(cols)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
