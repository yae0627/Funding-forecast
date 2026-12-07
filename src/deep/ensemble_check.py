"""检验 GBM 与 iTransformer 的组合能否稳定优于 GBM 单独（四个月滚动）。

动机：两者的偏差方向相反（8 月 GBM 申购 +15%、iTransformer −22%），
等权平均可能把偏差抵消掉。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models"), str(SRC / "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M      # noqa: I001
import train_lgbm as T

import build as B
import lightgbm as lgb
import numpy as np
import pandas as pd

DEN = {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"}


def fit(d, t, tr, feats):
    m = lgb.LGBMRegressor(**T.LGB_PARAMS)
    m.fit(d.loc[tr, feats], (d.loc[tr, t] / d.loc[tr, DEN[t]]).to_numpy())
    return m


def pred(d, m, t, rows, feats):
    return np.clip(m.predict(d.loc[rows, feats]), 0, None) * d.loc[rows, DEN[t]].to_numpy()


def patch(d, rows, lvl):
    for c in ("p", "r"):
        for w in (7, 14, 28):
            d.loc[rows, f"{c}_lvl{w}"] = lvl[f"{c}_lvl{w}"]
        d.loc[rows, f"{c}_mom7_28"] = lvl[f"{c}_mom7_28"]
        wd = d.loc[rows, "weekday"].astype(int).tolist()
        d.loc[rows, f"{c}_lvlwd28"] = [lvl[f"{c}_lvlwd28_{k}"] for k in wd]
    d.loc[rows, "n_user_28"] = lvl["n_user_28"]


def gbm_month(dw, dm, daily, fw, fm, month_start):
    lo, hi = month_start, month_start + pd.offsets.MonthEnd(0)
    tr_w = dw.index[dw.report_date < lo]
    tr_m = dm.index[dm.report_date < lo]
    rows = dw.index[(dw.report_date >= lo) & (dw.report_date <= hi)]
    day = dw.loc[rows, "report_date"].dt.day.to_numpy()
    h1, h2 = day <= 15, day >= 16

    p1 = {}
    for t in ("purchase", "redeem"):
        p1[t] = pred(dw, fit(dw, t, tr_w, fw), t, rows, fw)

    synth = pd.concat([
        daily.loc[:lo - pd.Timedelta(days=1), ["purchase", "redeem", "n_user"]],
        pd.DataFrame({"purchase": p1["purchase"][h1], "redeem": p1["redeem"][h1],
                      "n_user": daily.loc[:lo - pd.Timedelta(days=1), "n_user"].iloc[-1]},
                     index=dw.loc[rows, "report_date"].to_numpy()[h1])])
    lvl = B.level_features(synth, lo + pd.Timedelta(days=14))
    rows_h2 = dm.index[(dm.report_date >= lo + pd.Timedelta(days=15)) &
                       (dm.report_date <= hi)]
    patch(dm, rows_h2, lvl)
    p2 = pred(dm, fit(dm, "purchase", tr_m, fm), "purchase", rows_h2, fm)

    return {"purchase": np.concatenate([p1["purchase"][h1], p2]),
            "redeem": p1["redeem"],
            "y": dw.loc[rows, ["purchase", "redeem"]].to_numpy()}


def mrpe(y, p):
    return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1.0)))


def main() -> None:
    dw, fw = T.prep(M.load_features("window"), "coarse")
    dm, fm = T.prep(M.load_features("midmonth"), "coarse")
    daily = pd.read_csv(M._env.PROCESSED / "daily.csv",
                        parse_dates=["report_date"]).set_index("report_date")
    deep = json.loads((M._env.REPORTS / "deep_eval.json").read_text(encoding="utf-8"))["rolling"]

    rows = []
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        key = month_start.strftime("%Y-%m")
        g = gbm_month(dw, dm, daily, fw, fm, month_start)
        n = len(g["y"])
        for name, deep_key in (("iTransformer", "iTransformer"), ("LinearProbe", "LinearProbe")):
            if key not in deep or deep_key not in deep[key]:
                continue
            dp = np.array(deep[key][deep_key]["pred"])[:, :n]     # 截到当月长度
            y = g["y"].T
            for w in (0.4, 0.5, 0.6, 0.7, 1.0):
                p = np.vstack([w * g["purchase"] + (1 - w) * dp[0],
                               w * g["redeem"] + (1 - w) * dp[1]])
                rows.append({"month": key, "pair": f"GBM+{name}", "w": w,
                             "mrpe": 0.45 * mrpe(y[0], p[0]) + 0.55 * mrpe(y[1], p[1])})
            # GBM 单独
        rows.append({"month": key, "pair": "GBM only", "w": 1.0,
                     "mrpe": 0.45 * mrpe(g["y"].T[0], g["purchase"])
                     + 0.55 * mrpe(g["y"].T[1], g["redeem"])})

    df = pd.DataFrame(rows)
    print("各月加权 MRPE")
    print(df.pivot_table(index="month", columns=["pair", "w"], values="mrpe").round(3).to_string())
    print("\n四个月平均（按组合与权重）")
    print(df.groupby(["pair", "w"]).mrpe.mean().round(3).to_string())


if __name__ == "__main__":
    main()
