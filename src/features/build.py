"""阶段 2 特征工程：把阶段 1 的结论落成"一行一天"的特征表。

核心设计（两句话）：
  1. **所有特征都必须能在"预测窗口开始之前"算出来**——因为 9 月要给 30 天预测，
     9/2 之后就没有真实滞后值可用了；
  2. 因此水平类特征统一用"as-of 参考日"冻结：训练/验证用窗口开始前的最后一天，
     预测期统一用 2014-08-31。

两种 as-of 模式（对照实验用）：
  - window   ：asof = 当月 1 日的前一天（**与真实 30 天预测一致，默认用这个**）
  - dayahead ：asof = t-1（单步预测，乐观上界，只用于诊断）

运行：
    python src/features/build.py            # 两种模式各生成一份
输出：
    data/processed/features_window.csv      # 正式使用
    data/processed/features_dayahead.csv    # 对照
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import _env  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------- 节假日日历
# (类型, 放假首日, 放假末日)。只列数据覆盖期（2013-07 ~ 2014-10）内的法定假期。
HOLIDAYS = [
    ("中秋", "2013-09-19", "2013-09-21"),
    ("国庆", "2013-10-01", "2013-10-07"),
    ("元旦", "2014-01-01", "2014-01-01"),
    ("春节", "2014-01-31", "2014-02-06"),
    ("清明", "2014-04-05", "2014-04-07"),
    ("五一", "2014-05-01", "2014-05-03"),
    ("端午", "2014-05-31", "2014-06-02"),
    ("中秋", "2014-09-06", "2014-09-08"),
    ("国庆", "2014-10-01", "2014-10-07"),
]

TRAIN_END = pd.Timestamp("2014-07-31")
VALID_START, VALID_END = pd.Timestamp("2014-08-01"), pd.Timestamp("2014-08-31")
TEST_START, TEST_END = pd.Timestamp("2014-09-01"), pd.Timestamp("2014-09-30")
MIN_HISTORY = 14          # 计算水平特征至少需要多少天历史
LEVEL_WINDOWS = (7, 14, 28)


# ---------------------------------------------------------------- 基础数据
def load_daily() -> pd.DataFrame:
    sys.path.insert(0, str(SRC / "analysis"))
    import common as C  # 复用阶段 1 的加载/缓存逻辑

    d = C.load_daily()
    return d[["report_date", "purchase", "redeem", "n_user"]].set_index("report_date")


def calendar_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """日历类特征：全部只依赖日期本身，天然无泄漏。"""
    df = pd.DataFrame({"report_date": dates})
    df["weekday"] = df.report_date.dt.dayofweek
    df["is_weekend"] = (df.weekday >= 5).astype(int)
    df["dom"] = df.report_date.dt.day
    month_end = df.report_date.dt.to_period("M").dt.end_time.dt.normalize()
    df["dte"] = (month_end - df.report_date).dt.days          # 距月末天数，0 = 最后一天
    df["is_month_last5"] = (df.dte <= 4).astype(int)          # 最后 5 天（含最后一天）

    df["holiday_type"] = "none"
    df["holiday_phase"] = "none"
    for htype, start, end in HOLIDAYS:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        during = (df.report_date >= s) & (df.report_date <= e)
        df.loc[during, "holiday_type"] = htype
        df.loc[during, "holiday_phase"] = "during"
        pre = (df.report_date >= s - pd.Timedelta(days=3)) & (df.report_date < s)
        df.loc[pre & (df.holiday_phase == "none"), "holiday_phase"] = "pre3"
        post1 = df.report_date == e + pd.Timedelta(days=1)
        df.loc[post1 & (df.holiday_phase == "none"), "holiday_phase"] = "post1"
        post = (df.report_date > e + pd.Timedelta(days=1)) & \
               (df.report_date <= e + pd.Timedelta(days=7))
        df.loc[post & (df.holiday_phase == "none"), "holiday_phase"] = "post2_7"

    # 国庆前 7 天窗口：阶段 1 发现"节前走弱"要从 T-7 开始算
    df["is_guoqing_pre"] = 0
    for _t, start, _e in [h for h in HOLIDAYS if h[0] == "国庆"]:
        s = pd.Timestamp(start)
        win = (df.report_date >= s - pd.Timedelta(days=7)) & (df.report_date < s)
        df.loc[win, "is_guoqing_pre"] = 1
    # 国庆前 7 天里，m_position 不再生效（见阶段 1 §9.1）
    df["m_position_active"] = ((df.is_guoqing_pre == 0) & (df.dte <= 4)).astype(int)
    return df


def asof_dates(dates: pd.DatetimeIndex, mode: str) -> pd.Series:
    """为每一行确定 as-of 参考日（只能用这一天及以前的数据）。"""
    if mode == "dayahead":
        return pd.Series(dates - pd.Timedelta(days=1), index=dates)
    if mode == "window":
        month_start = dates.to_period("M").to_timestamp()
        return pd.Series(month_start - pd.Timedelta(days=1), index=dates)
    if mode == "midmonth":
        # 1~15 日：上月末快照；16 日~月末：当月 15 日快照
        # 注意：9 月没有 9/15 的真实数据，所以这个模式**只能用于离线诊断**，
        # 生成的表会把 test 行丢掉（见 build()）。
        month_start = dates.to_period("M").to_timestamp()
        prev_end = month_start - pd.Timedelta(days=1)
        mid = month_start + pd.Timedelta(days=14)
        asof = np.where(dates.day <= 15, prev_end, mid)
        return pd.Series(pd.to_datetime(asof), index=dates)
    raise ValueError(mode)


def level_features(daily: pd.DataFrame, asof: pd.Timestamp) -> dict:
    """基于 asof 及以前的历史，算水平类特征（每个 asof 只算一次）。

    注意：`lvlwd28` 必须按**行所在的星期几**给值，而不是按 asof 的星期几。
    所以这里对 7 个 weekday 各算一份，merge 之后按行的 weekday 取。
    """
    hist = daily.loc[:asof]
    out = {"asof": asof, "hist_days": len(hist)}
    if len(hist) < MIN_HISTORY:
        return out
    for col in ("purchase", "redeem"):
        s = hist[col]
        for w in LEVEL_WINDOWS:
            out[f"{col[0]}_lvl{w}"] = float(s.tail(w).mean())
        out[f"{col[0]}_mom7_28"] = float(s.tail(7).mean() / s.tail(28).mean() - 1)
        for k in range(7):
            same = hist[hist.index.dayofweek == k][col].tail(4)
            out[f"{col[0]}_lvlwd28_{k}"] = float(same.median()) if len(same) else np.nan
    out["n_user_28"] = float(hist.n_user.tail(28).mean())
    return out


def build(daily: pd.DataFrame, mode: str) -> pd.DataFrame:
    dates = pd.date_range("2013-07-01", TEST_END, freq="D")
    cal = calendar_frame(dates)

    asof = asof_dates(dates, mode)
    uniq = sorted(asof.unique())
    lvl = pd.DataFrame([level_features(daily, pd.Timestamp(a)) for a in uniq])
    lvl["asof"] = pd.to_datetime(lvl["asof"])
    lvl = lvl.set_index("asof")

    df = cal.copy()
    df["asof_date"] = asof.values
    df = df.merge(lvl, left_on="asof_date", right_index=True, how="left")
    df["days_since_asof"] = (df.report_date - df.asof_date).dt.days

    # 按行所在的星期几，取对应的"同星期几水平"
    row_idx = np.arange(len(df))
    for c in ("p", "r"):
        arr = df[[f"{c}_lvlwd28_{k}" for k in range(7)]].to_numpy()
        df[f"{c}_lvlwd28"] = arr[row_idx, df.weekday.to_numpy()]

    # 目标列：训练/验证有真实值，预测期为 NaN
    tgt = daily[["purchase", "redeem"]]
    df = df.merge(tgt, left_on="report_date", right_index=True, how="left")

    # 划分
    df["split"] = np.select(
        [df.report_date <= TRAIN_END,
         (df.report_date >= VALID_START) & (df.report_date <= VALID_END)],
        ["train", "valid"], default="test")

    # 历史不足的行无法算水平特征，直接丢弃
    need = ["p_lvl28", "r_lvl28"]
    dropped = int(df[need].isna().any(axis=1).sum())
    df = df.dropna(subset=need).reset_index(drop=True)

    # midmonth 模式只能做离线诊断：9 月没有 9/15 的真实数据，
    # 给 test 行算出来的"9/15 快照"其实是 8/31 的数据，口径失真，直接丢掉。
    if mode == "midmonth":
        n_test = int((df.split == "test").sum())
        df = df[df.split != "test"].reset_index(drop=True)
        print(f"  [{mode}] 诊断模式：丢弃 {n_test} 行 test（9 月无 9/15 数据）")

    print(f"[{mode}] 行数 {len(df)}（丢弃历史不足 {dropped} 行）"
          f" | train {int((df.split == 'train').sum())}"
          f" | valid {int((df.split == 'valid').sum())}"
          f" | test {int((df.split == 'test').sum())}")
    return df


FEATURE_ORDER = [
    "report_date", "split", "asof_date", "days_since_asof",
    "weekday", "is_weekend", "dom", "dte", "is_month_last5",
    "holiday_type", "holiday_phase", "is_guoqing_pre", "m_position_active",
    "p_lvl7", "p_lvl14", "p_lvl28", "p_lvlwd28", "p_mom7_28",
    "r_lvl7", "r_lvl14", "r_lvl28", "r_lvlwd28", "r_mom7_28",
    "n_user_28", "purchase", "redeem",
]


def main() -> None:
    daily = load_daily()
    for mode in ("window", "dayahead", "midmonth"):
        df = build(daily, mode)
        out = _env.PROCESSED / f"features_{mode}.csv"
        df[FEATURE_ORDER].to_csv(out, index=False, encoding="utf-8")
        print(f"  写出 {out}")

    # 打印 9 月关键日期，人工核对日历特征
    w = pd.read_csv(_env.PROCESSED / "features_window.csv", parse_dates=["report_date"])
    key = ["2014-09-08", "2014-09-24", "2014-09-29", "2014-09-30"]
    print("\n9 月关键日期核对（window 模式）:")
    cols = ["report_date", "weekday", "dte", "holiday_type", "holiday_phase",
            "is_guoqing_pre", "m_position_active", "days_since_asof"]
    print(w[w.report_date.isin(pd.to_datetime(key))][cols].to_string(index=False))


if __name__ == "__main__":
    main()
