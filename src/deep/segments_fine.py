"""探索更细的分群粒度：10 档余额 / 城市×余额档，先看各格子的体量是否够。"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

import _env

RAW = _env.DATA_RAW
EDGES_10 = [-1, 0, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, np.inf]
LABELS_10 = ["0", "0-10元", "10-100元", "100-300元", "300-1k", "1k-3k",
             "3k-1w", "1w-3w", "3w-10w", ">10w"]
EDGES_C = [-1, 0, 1e4, 1e5, 1e6, np.inf]
LABELS_C = ["0", "0-100元", "100-1k", "1k-1w", ">1w"]


def main() -> None:
    b = pd.read_csv(RAW / "user_balance_table.csv",
                    usecols=["user_id", "report_date", "tBalance",
                             "total_purchase_amt", "total_redeem_amt"])
    b["report_date"] = pd.to_datetime(b.report_date.astype(str), format="%Y%m%d")
    prof = pd.read_csv(RAW / "user_profile_table.csv", usecols=["user_id", "city"])

    # ---------- 10 档 ----------
    b["tier10"] = pd.cut(b.tBalance, bins=EDGES_10, labels=LABELS_10)
    t10 = b.groupby(["report_date", "tier10"], observed=True)["total_purchase_amt"].sum().unstack("tier10")
    share = (t10.sum() / t10.sum().sum() * 100).round(2)
    print("[10 档] 申购占比 %:")
    print(share.to_string())
    keep = share[share >= 0.2].index.tolist()
    print(f"  占比 ≥0.2% 的档: {keep}")

    # ---------- 城市 × 余额档 ----------
    m = b.merge(prof, on="user_id", how="left")
    m["tierC"] = pd.cut(m.tBalance, bins=EDGES_C, labels=LABELS_C)
    cell = m.groupby(["report_date", "city", "tierC"], observed=True)[
        "total_purchase_amt"].sum().unstack(["city", "tierC"])
    tot = cell.sum()
    share_c = (tot / tot.sum() * 100).round(2)
    print("\n[城市 × 5 档] 各格申购占比 %:")
    print(share_c.sort_values(ascending=False).to_string())
    keep_c = share_c[share_c >= 0.5]
    print(f"\n  占比 ≥0.5% 的格子: {len(keep_c)} / {len(share_c)}，合计 {keep_c.sum():.1f}%")

    # 保存两种分群
    out10 = pd.DataFrame(index=t10.index)
    for c in keep:
        out10[f"p_{c}"] = t10[c]
    r10 = b.groupby(["report_date", "tier10"], observed=True)["total_redeem_amt"].sum().unstack("tier10")
    for c in keep:
        out10[f"r_{c}"] = r10[c]
    out10.to_csv(_env.PROCESSED / "segment10_daily.csv", encoding="utf-8")
    print(f"\n10 档表已写出（{out10.shape[0]} 天 × {out10.shape[1]} 列）")

    out_c = pd.DataFrame(index=cell.index)
    for col in keep_c.index:
        out_c[f"p_{col[0]}_{col[1]}"] = cell[col]
    rc = m.groupby(["report_date", "city", "tierC"], observed=True)["total_redeem_amt"].sum().unstack(["city", "tierC"])
    for col in keep_c.index:
        out_c[f"r_{col[0]}_{col[1]}"] = rc[col]
    out_c.to_csv(_env.PROCESSED / "segment_city_daily.csv", encoding="utf-8")
    print(f"城市×档表已写出（{out_c.shape[0]} 天 × {out_c.shape[1]} 列）")


if __name__ == "__main__":
    main()
