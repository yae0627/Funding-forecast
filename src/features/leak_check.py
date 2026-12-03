"""阶段 2 特征表的自动检查：泄漏、时间一致性、日历正确性。

原则：**任何"看起来对"的特征表都要能被脚本验证**，否则后面调模型时
分不清"模型不行"还是"特征漏了未来"。

运行：python src/features/leak_check.py
退出码：0 = 全过；1 = 有失败项
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "analysis"))

import _env  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  —— {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> None:
    path = _env.PROCESSED / "features_window.csv"
    df = pd.read_csv(path, parse_dates=["report_date", "asof_date"])
    daily = C.load_daily().set_index("report_date")

    # 1. 基本结构
    check("文件可读且行数合理", len(df) > 400, f"{len(df)} 行")
    split_counts = df.split.value_counts().to_dict()
    check("split 划分正确（train=365 / valid=31 / test=30）",
          split_counts == {"train": 365, "valid": 31, "test": 30}, str(split_counts))

    # 2. as-of 必须严格早于当天（这是"无未来信息"的核心断言）
    check("asof_date 严格早于 report_date",
          bool((df.asof_date < df.report_date).all()),
          f"最小间隔 {(df.report_date - df.asof_date).dt.days.min()} 天")

    # 3. days_since_asof 与实际间隔一致
    gap = (df.report_date - df.asof_date).dt.days
    check("days_since_asof 与实际间隔一致", bool((gap == df.days_since_asof).all()))

    # 4. 预测期的 as-of 必须统一冻结在 8/31
    test = df[df.split == "test"]
    check("9 月所有行的 as-of 都是 2014-08-31",
          bool((test.asof_date == pd.Timestamp("2014-08-31")).all()))

    # 5. 目标列：训练/验证有值、预测期必须为空
    check("train/valid 目标完整",
          bool(df[df.split != "test"][["purchase", "redeem"]].notna().all().all()))
    check("test 目标为空（不能偷看答案）",
          bool(df[df.split == "test"][["purchase", "redeem"]].isna().all().all()))

    # 6. 抽样重算水平特征（最容易算错的地方）
    rng = np.random.default_rng(42)
    sample = df[df.split != "test"].sample(6, random_state=42)
    worst = 0.0
    for _, r in sample.iterrows():
        hist = daily.loc[:r.asof_date, "purchase"]
        want28 = hist.tail(28).mean()
        same = daily.loc[:r.asof_date]
        same = same[same.index.dayofweek == int(r.weekday)]["purchase"].tail(4).median()
        worst = max(worst,
                    abs(want28 - r.p_lvl28) / want28,
                    abs(same - r.p_lvlwd28) / same)
    check("抽样重算 p_lvl28 / p_lvlwd28 一致", worst < 1e-9, f"最大相对误差 {worst:.2e}")

    # 7. 日历正确性
    def row(d: str) -> pd.Series:
        return df[df.report_date == pd.Timestamp(d)].iloc[0]

    check("2014-09-08 = 中秋·节中·周一",
          row("2014-09-08").holiday_type == "中秋"
          and row("2014-09-08").holiday_phase == "during"
          and row("2014-09-08").weekday == 0)
    check("2013-10-01 / 2014-01-31 = 国庆 / 春节 节中",
          row("2013-10-01").holiday_type == "国庆"
          and row("2014-01-31").holiday_type == "春节")
    pre = df[(df.report_date >= "2014-09-24") & (df.report_date <= "2014-09-30")]
    check("9/24~9/30 = 国庆前 7 天窗口",
          bool((pre.is_guoqing_pre == 1).all()))
    check("国庆前窗口内 m_position 不生效",
          bool((pre.m_position_active == 0).all()))
    check("月末最后 5 天标记正确（2014-08-27~31）",
          bool((df[(df.report_date >= "2014-08-27") & (df.report_date <= "2014-08-31")]
                .is_month_last5 == 1).all()))

    # 8. 特征不能是常数（常数对模型无意义）
    feat_cols = [c for c in df.columns if c not in
                 ("report_date", "split", "asof_date", "purchase", "redeem")]
    const = [c for c in feat_cols if df[c].nunique(dropna=False) <= 1]
    check("没有常数特征", not const, str(const))

    # 9. 训练/预测期的 days_since_asof 分布应相近（否则输入分布漂移）
    tr = df[df.split == "train"].days_since_asof
    te = df[df.split == "test"].days_since_asof
    check("train/test 的 days_since_asof 同量级",
          abs(tr.mean() - te.mean()) < 3,
          f"train 均值 {tr.mean():.1f}，test 均值 {te.mean():.1f}")

    # 10. 提醒：目标列不能进特征
    print("\n提示：建模时特征列必须排除 "
          "['report_date','split','asof_date','purchase','redeem']")
    print(f"\n结果：{'全部通过' if not FAILS else '失败 ' + str(FAILS)}")
    sys.exit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()
