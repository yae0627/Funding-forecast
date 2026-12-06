"""阶段 3/4 收尾：滚动验证 + 最后一次确定性优化。

在 2014-05 ~ 2014-08 四个滚动窗口上，用**完整流水线**（申购 = 窗口模型 1~15 日
+ 自刷新 16~月末；赎回 = 单段）评估三件事：

  1. 动量修正：pred × (1 + α·mom7_28)，α ∈ {0, 0.5, 1.0, 1.5}
  2. 组合预测：pred = w·GBM + (1−w)·星期几均值，w ∈ {0, 0.5, 0.75, 1}
  3. 二者叠加

选择标准：**四个月的平均 MRPE**（而不是只看 8 月），避免"单月运气"。

运行：python src/models/rolling_eval.py
输出：reports/rolling_eval.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models"), str(SRC / "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M      # noqa: I001  注入 .pylibs
import train_lgbm as T

import build as B
import lightgbm as lgb
import numpy as np
import pandas as pd

DEN = {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"}
ALPHAS = [0.0, 0.5, 1.0, 1.5]
WEIGHTS = [0.5, 0.75, 1.0]      # GBM 权重；1.0 = 不用基线


def fit(d, t, tr, feats):
    m = lgb.LGBMRegressor(**T.LGB_PARAMS)
    m.fit(d.loc[tr, feats], (d.loc[tr, t] / d.loc[tr, DEN[t]]).to_numpy())
    return m


def pred(d, m, t, rows, feats):
    ratio = np.clip(m.predict(d.loc[rows, feats]), 0, None)
    return ratio * d.loc[rows, DEN[t]].to_numpy()


def patch(d, rows, lvl):
    for c in ("p", "r"):
        for w in (7, 14, 28):
            d.loc[rows, f"{c}_lvl{w}"] = lvl[f"{c}_lvl{w}"]
        d.loc[rows, f"{c}_mom7_28"] = lvl[f"{c}_mom7_28"]
        wd = d.loc[rows, "weekday"].astype(int).tolist()
        d.loc[rows, f"{c}_lvlwd28"] = [lvl[f"{c}_lvlwd28_{k}"] for k in wd]
    d.loc[rows, "n_user_28"] = lvl["n_user_28"]


def main() -> None:
    df_w = M.load_features("window")
    df_m = M.load_features("midmonth")
    daily = pd.read_csv(M._env.PROCESSED / "daily.csv",
                        parse_dates=["report_date"]).set_index("report_date")
    dw, fw = T.prep(df_w, "coarse")
    dm, fm = T.prep(df_m, "coarse")

    months = pd.period_range("2014-05", "2014-08", freq="M")
    records = []

    for mth in months:
        lo, hi = mth.start_time, mth.end_time.normalize()
        tr_w = dw.index[dw.report_date < lo]
        tr_m = dm.index[dm.report_date < lo]
        rows_m = dw.index[(dw.report_date >= lo) & (dw.report_date <= hi)]
        day = dw.loc[rows_m, "report_date"].dt.day.to_numpy()
        h1, h2 = day <= 15, day >= 16

        # 星期几均值基线（只用训练期）
        base_pred = {}
        for t in ("purchase", "redeem"):
            tr = dw.loc[tr_w]
            factor = (tr[t] / tr[DEN[t]]).groupby(tr.weekday.astype(int)).mean()
            base_pred[t] = (dw.loc[rows_m, "weekday"].astype(int).map(factor).to_numpy()
                            * dw.loc[rows_m, DEN[t]].to_numpy())

        # 第一段预测（窗口模型）
        p1 = {}
        for t in ("purchase", "redeem"):
            model = fit(dw, t, tr_w, fw)
            p1[t] = pred(dw, model, t, rows_m, fw)

        # 合成历史 → 刷新锚点 → 第二段预测（申购用 midmonth 模型）
        synth = pd.concat([
            daily.loc[:lo - pd.Timedelta(days=1), ["purchase", "redeem", "n_user"]],
            pd.DataFrame({"purchase": p1["purchase"][h1], "redeem": p1["redeem"][h1],
                          "n_user": daily.loc[:lo - pd.Timedelta(days=1), "n_user"].iloc[-1]},
                         index=dw.loc[rows_m, "report_date"].to_numpy()[h1]),
        ])
        lvl = B.level_features(synth, mth.start_time + pd.Timedelta(days=14))
        rows_h2 = dm.index[(dm.report_date >= lo + pd.Timedelta(days=15)) &
                           (dm.report_date <= hi)]
        patch(dm, rows_h2, lvl)
        m_mid = fit(dm, "purchase", tr_m, fm)
        p2_purchase = pred(dm, m_mid, "purchase", rows_h2, fm)

        gbm = {"purchase": np.concatenate([p1["purchase"][h1], p2_purchase]),
               "redeem": p1["redeem"]}
        mom = {"purchase": float(dw.loc[rows_m[0], "p_mom7_28"]),
               "redeem": float(dw.loc[rows_m[0], "r_mom7_28"])}

        for t in ("purchase", "redeem"):
            y = dw.loc[rows_m, t].to_numpy()
            for alpha in ALPHAS:
                adj = gbm[t] * (1 + alpha * mom[t])
                for w in WEIGHTS:
                    p = w * adj + (1 - w) * base_pred[t]
                    records.append({
                        "month": str(mth), "target": t, "alpha": alpha, "w": w,
                        "mrpe": float(M.rel_error(y, p).mean()),
                        "bias": float(((p - y) / y).mean()),
                    })

    df = pd.DataFrame(records)
    print("=" * 84)
    print("滚动验证：四个月平均（申购/赎回分别汇总）")
    print("=" * 84)
    for t in ("purchase", "redeem"):
        sub = df[df.target == t]
        piv = sub.pivot_table(index="alpha", columns="w", values="mrpe")
        print(f"\n[{t}] 平均 MRPE（行=动量 α，列=GBM 权重）")
        print(piv.round(3).to_string())
        best = sub.groupby(["alpha", "w"]).mrpe.mean().idxmin()
        print(f"  最优: α={best[0]}, w={best[1]} → MRPE {sub.groupby(['alpha','w']).mrpe.mean().min():.3f}"
              f"（α=0,w=1 基准 {sub[(sub.alpha==0)&(sub.w==1)].mrpe.mean():.3f}）")

    print("\n各月的 8 月单独表现（用于对照单月验证的偏差）:")
    aug = df[(df.month == "2014-08")]
    for t in ("purchase", "redeem"):
        sub = aug[aug.target == t]
        base = sub[(sub.alpha == 0) & (sub.w == 1)].mrpe.iloc[0]
        best = sub.mrpe.min()
        print(f"  {t}: 基准 {base:.3f} → 调优后最优 {best:.3f}")

    out = {"records": df.to_dict("records")}
    (_p := M._env.REPORTS / "rolling_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写出 {_p}")


if __name__ == "__main__":
    main()
