"""分群探索：把 2 条总量序列拆成多条分群序列，看哪种种群划分更有信息量。

两种划法：
  A. 按城市（7 个静态分组，来自 user_profile_table）
  B. 按当日余额分档（动态分组，分档合计恒等于总量）
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

import _env

RAW = _env.DATA_RAW


def load_balance() -> pd.DataFrame:
    b = pd.read_csv(RAW / "user_balance_table.csv",
                    usecols=["user_id", "report_date", "tBalance",
                             "total_purchase_amt", "total_redeem_amt"])
    b["report_date"] = pd.to_datetime(b.report_date.astype(str), format="%Y%m%d")
    return b


def main() -> None:
    b = load_balance()
    prof = pd.read_csv(RAW / "user_profile_table.csv", usecols=["user_id", "city"])
    print(f"交易记录 {len(b):,} 行，用户 {b.user_id.nunique():,}，城市取值 {prof.city.nunique()}")

    # ---------- A. 按城市 ----------
    m = b.merge(prof, on="user_id", how="left")
    city = m.groupby(["report_date", "city"])[["total_purchase_amt", "total_redeem_amt"]].sum()
    city = city.unstack("city")
    print("\n[按城市] 各城市申购占总量比例:")
    share = city["total_purchase_amt"].sum() / city["total_purchase_amt"].sum().sum()
    print((share.sort_values(ascending=False) * 100).round(1).to_string())
    corr = city["total_purchase_amt"].corr()
    off = corr.values[np.triu_indices_from(corr, 1)]
    print(f"城市间申购序列相关: 均值 {off.mean():.2f} 最低 {off.min():.2f}")

    # ---------- B. 按余额分档（动态） ----------
    edges = [-1, 0, 1e3, 1e4, 1e5, 1e6, np.inf]
    labels = ["0", "0~10元", "10~100元", "100~1k", "1k~1w", ">1w"]
    b["tier"] = pd.cut(b.tBalance, bins=edges, labels=labels)
    tier = b.groupby(["report_date", "tier"], observed=True)[
        ["total_purchase_amt", "total_redeem_amt"]].sum().unstack("tier")
    print("\n[余额分档] 各档申购/赎回占总量比例:")
    sp = tier["total_purchase_amt"].sum() / tier["total_purchase_amt"].sum().sum()
    sr = tier["total_redeem_amt"].sum() / tier["total_redeem_amt"].sum().sum()
    print(pd.DataFrame({"申购%": sp * 100, "赎回%": sr * 100}).round(1).to_string())
    corr_t = tier["total_purchase_amt"].corr()
    off_t = corr_t.values[np.triu_indices_from(corr_t, 1)]
    print(f"分档间申购序列相关: 均值 {off_t.mean():.2f} 最低 {off_t.min():.2f}")

    # ---------- 分档的时间稳定性 ----------
    print("\n[余额分档] 各档日均申购（万元）按季度:")
    q = tier["total_purchase_amt"].resample("QS").mean() / 1e6
    print(q.round(1).to_string())

    # ---------- 各档的波动性（相对于自身均值） ----------
    print("\n[各档] 变异系数（std/mean，衡量波动）:")
    cv = (tier["total_purchase_amt"].std() / tier["total_purchase_amt"].mean()).round(2)
    print(cv.to_string())

    # 保存供后续建模：只取申购的 6 档 + 赎回的 6 档
    p = tier["total_purchase_amt"].copy()
    p.columns = [f"p_{c}" for c in p.columns]
    r = tier["total_redeem_amt"].copy()
    r.columns = [f"r_{c}" for c in r.columns]
    panel = p.join(r)
    path = _env.PROCESSED / "segment_daily.csv"
    panel.to_csv(path, encoding="utf-8")
    print(f"\n分群日级表已写出 {path}（{panel.shape[0]} 天 × {panel.shape[1]} 列）")


if __name__ == "__main__":
    main()
