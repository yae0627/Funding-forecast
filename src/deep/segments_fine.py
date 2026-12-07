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

    # 全量面板供分月回测按当时可见的申购份额筛选。旧文件仍供阶段 7 脚本使用。
    r10 = b.groupby(["report_date", "tier10"], observed=True)["total_redeem_amt"].sum().unstack("tier10")
    rc = m.groupby(["report_date", "city", "tierC"], observed=True)["total_redeem_amt"].sum().unstack(["city", "tierC"])
    for name, purchases, redeems, selected in [
        ("segment10", t10, r10, keep),
        ("segment_city", cell, rc, keep_c.index),
    ]:
        labels = {c: "_".join(map(str, c)) if isinstance(c, tuple) else str(c)
                  for c in purchases.columns}
        full = pd.concat([purchases.set_axis(["p_" + labels[c] for c in purchases.columns], axis=1),
                          redeems.set_axis(["r_" + labels[c] for c in redeems.columns], axis=1)],
                         axis=1).fillna(0)
        full.to_csv(_env.PROCESSED / f"{name}_all.csv")
        chosen = [prefix + labels[c] for prefix in ("p_", "r_") for c in selected]
        full[chosen].to_csv(_env.PROCESSED / f"{name}_daily.csv")
        print(f"{name}：全量 {full.shape[1]} 列，旧版筛选 {len(chosen)} 列")


if __name__ == "__main__":
    main()
