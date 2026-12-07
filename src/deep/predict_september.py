"""用 iTransformer 生成 9 月预测（与 GBM 对照，不直接提交）。

训练窗口结束日 ≤ 2014-07-31（保证 31 天视野落在已知区间），
预测窗口结束于 2014-08-31，输出 9/1~9/30。

运行：python src/deep/predict_september.py
输出：submission/deep_predict_table.csv、reports/deep_sep.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "deep"), str(SRC / "models")):
    if p not in sys.path:
        sys.path.insert(0, p)

import itransformer as IT  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    df, targets, covariates = IT.build_panel()
    pred, best, used = IT.predict_final(df, targets, covariates,
                                        pd.Timestamp("2014-07-31"),
                                        pd.Timestamp("2014-08-31"))
    print(f"  训练完成：内层 L1 {best:.3f}，epochs {used}")
    pred = pred[:, :30]                                     # 9/1~9/30
    dates = pd.date_range("2014-09-01", periods=30, freq="D")
    out = pd.DataFrame({
        "report_date": dates.strftime("%Y%m%d").astype(int),
        "purchase": np.rint(np.clip(pred[0], 0, None)).astype("int64"),
        "redeem": np.rint(np.clip(pred[1], 0, None)).astype("int64"),
    })
    path = Path(SRC).parent / "submission" / "deep_predict_table.csv"
    out.to_csv(path, index=False, header=False, encoding="utf-8")

    gbm = pd.read_csv(Path(SRC).parent / "submission" / "tc_comp_predict_table.csv",
                      header=None, names=["report_date", "purchase", "redeem"])
    print("\n9 月预测对比（日均，万元）")
    print(f"  GBM（当前提交） : 申购 {gbm.purchase.mean() / 1e6:6.0f}  赎回 {gbm.redeem.mean() / 1e6:6.0f}")
    print(f"  iTransformer   : 申购 {out.purchase.mean() / 1e6:6.0f}  赎回 {out.redeem.mean() / 1e6:6.0f}")
    ens = 0.7 * gbm[["purchase", "redeem"]].to_numpy() + 0.3 * out[["purchase", "redeem"]].to_numpy()
    print(f"  0.7 GBM + 0.3 deep : 申购 {ens[:, 0].mean() / 1e6:6.0f}  赎回 {ens[:, 1].mean() / 1e6:6.0f}")

    (Path(SRC).parent / "reports" / "deep_sep.json").write_text(
        json.dumps({"deep_mean_wan": {"purchase": float(out.purchase.mean() / 1e6),
                                      "redeem": float(out.redeem.mean() / 1e6)}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写出 {path}")


if __name__ == "__main__":
    main()
