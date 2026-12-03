"""阶段 3：自刷新（self-refresh）——可部署版的"月中刷新"。

思路：
  9 月 1 日没有 9/15 的真实数据，但**可以先用模型把 9/1~9/15 预测出来**，
  把这段"预测值"接到 8/31 后面，拼成一条**合成历史**，
  再用它当 9/15 的锚点去预测 9/16~9/30。

验证方式（8 月复现同样的流程）：
  1. 窗口模型预测 8/1~8/15（锚点 7/31，特征由真实数据算出）；
  2. 把两个目标的预测值接到 7/31 后面，得到"合成历史"，算 as-of 8/15 的水平特征；
  3. 用 midmonth 模型（真实特征训练）预测 8/16~8/31，但特征换成合成锚点算出来的；
  4. 对比 v4（不刷新）、v6（真刷新，不可部署）、v7（自刷新，可部署）。

运行：python src/models/self_refresh.py
输出：reports/self_refresh.json、reports/figures/fig_self_refresh.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M  # noqa: I001
import train_lgbm as T

import build as B          # features/build.py：复用 level_features()
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REFRESH_DATE = pd.Timestamp("2014-08-15")
DEN = {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"}


def fit(d, target, den, feats, tr):
    model = lgb.LGBMRegressor(**T.LGB_PARAMS)
    model.fit(d.loc[tr, feats], (d.loc[tr, target] / d.loc[tr, den]).to_numpy())
    return model


def predict(d, model, den, feats, rows) -> np.ndarray:
    ratio = np.clip(model.predict(d.loc[rows, feats]), 0, None)
    return ratio * d.loc[rows, den].to_numpy()


def patch_levels(d: pd.DataFrame, rows: pd.Index, lvl: dict) -> None:
    """用合成锚点算出的水平特征，覆盖指定行的水平列。"""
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

    train_dates = df_w.loc[df_w.split == "train", "report_date"]
    valid_dates = df_w.loc[df_w.split == "valid", "report_date"]
    va_dates = pd.DatetimeIndex(sorted(valid_dates))
    first_half = va_dates.day <= 15
    second_half = va_dates.day >= 16

    dw, feats_w = T.prep(df_w, "coarse")
    dm, feats_m = T.prep(df_m, "coarse")
    tr_w = dw.index[dw.report_date.isin(train_dates)]
    tr_m = dm.index[dm.report_date.isin(train_dates)]
    va_w = dw.index[dw.report_date.isin(valid_dates)]

    # ---------- 1. 窗口模型预测 8/1~8/15（两个目标） ----------
    h1_pred = {}
    for t in ("purchase", "redeem"):
        m_win = fit(dw, t, DEN[t], feats_w, tr_w)
        h1_pred[t] = predict(dw, m_win, DEN[t], feats_w, va_w)[first_half]

    # ---------- 2. 合成历史 = 真实数据到 7/31 + 预测的 8/1~8/15 ----------
    hist = daily.loc[:"2014-07-31", ["purchase", "redeem", "n_user"]].copy()
    synth_rows = pd.DataFrame({
        "purchase": h1_pred["purchase"],
        "redeem": h1_pred["redeem"],
        "n_user": hist.n_user.iloc[-1],       # 人数无预测，沿用最后已知值
    }, index=va_dates[first_half])
    synth = pd.concat([hist, synth_rows])
    lvl = B.level_features(synth, REFRESH_DATE)

    # ---------- 3. 用合成锚点覆盖 midmonth 表下半月的水平特征 ----------
    rows_h2 = dm.index[(dm.split == "valid") & (dm.report_date.dt.day >= 16)]
    patch_levels(dm, rows_h2, lvl)

    # ---------- 4. midmonth 模型 + 自刷新特征 → 预测下半月 ----------
    out, preds = {}, {}
    y_all = {t: df_w.loc[df_w.split == "valid", t].to_numpy() for t in ("purchase", "redeem")}
    for t in ("purchase", "redeem"):
        m_mid = fit(dm, t, DEN[t], feats_m, tr_m)
        p_h2 = predict(dm, m_mid, DEN[t], feats_m, rows_h2)
        pred = np.concatenate([h1_pred[t], p_h2])
        preds[t] = (pred, y_all[t])
        y = y_all[t]
        out[t] = {
            "h1_mrpe": float(M.rel_error(y[first_half], h1_pred[t]).mean()),
            "h2_mrpe": float(M.rel_error(y[second_half], p_h2).mean()),
            "all_mrpe": float(M.rel_error(y, pred).mean()),
            "h2_bias": float(((p_h2 - y[second_half]) / y[second_half]).mean()),
            "anchor_ratio": float(h1_pred[t].sum() / y[first_half].sum()),
        }
    out["weighted"] = 0.45 * out["purchase"]["all_mrpe"] + 0.55 * out["redeem"]["all_mrpe"]

    print("=" * 84)
    print("自刷新（可部署）· 2014-08 验证")
    print("=" * 84)
    ref = json.loads((M._env.REPORTS / "lgbm_compare.json").read_text(encoding="utf-8"))
    by_name = {r["variant"]: r for r in ref["variants"]}
    print(f"{'目标':<8}{'v4下半月':>10}{'v6下半月':>10}{'v7下半月':>10}"
          f"{'v4偏差':>9}{'v6偏差':>9}{'v7偏差':>9}")
    for t in ("purchase", "redeem"):
        v4h2 = by_name["v4 两项都改"][t]["h2"]
        v6h2 = by_name["v6 混合(诊断)"][t]["h2"]
        o = out[t]
        print(f"{t:<8}{v4h2['mrpe']:>10.3f}{v6h2['mrpe']:>10.3f}{o['h2_mrpe']:>10.3f}"
              f"{v4h2['bias']:>9.1%}{v6h2['bias']:>9.1%}{o['h2_bias']:>9.1%}")
        print(f"  锚点质量：预测的上半月合计 = 真实×{o['anchor_ratio']:.3f}")
    print(f"\n全月加权（全部用自刷新）：{out['weighted']:.3f}")
    best = 0.45 * out["purchase"]["all_mrpe"] + 0.55 * by_name["v4 两项都改"]["redeem"]["mrpe"]
    print(f"按目标开关（申购自刷新、赎回不刷新）：{best:.3f}")
    print(f"对照：v4 全不刷新 {ref['variants'][3]['weighted']:.3f} | "
          f"v6 真刷新（不可部署）{ref['variants'][5]['weighted']:.3f}")
    out["weighted_gated"] = best

    path = M._env.REPORTS / "self_refresh.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"指标已写出 {path}")

    # ---------------- 作图 ----------------
    M._env.use_cjk_font()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    labels = ["v4 不刷新", "v6 真刷新\n(不可部署)", "v7 自刷新\n(可部署)"]
    tgts = [("purchase", "申购"), ("redeem", "赎回")]
    x = np.arange(len(tgts))

    ax = axes[0]
    for i, (vname, off) in enumerate([("v4 两项都改", -.25), ("v6 混合(诊断)", 0.0)]):
        vals = [by_name[vname][t]["h2"]["mrpe"] for t, _ in tgts]
        ax.bar(x + off, vals, width=.25, label=labels[i],
               color=["#8fb8d8", "#c0392b"][i])
    ax.bar(x + .25, [out[t]["h2_mrpe"] for t, _ in tgts], width=.25,
           label=labels[2], color="#2e7d32")
    ax.set_xticks(x, [n for _, n in tgts], fontsize=10)
    ax.set_ylabel("下半月 MRPE")
    ax.set_title("A 刷新只对申购有效，赎回几乎没变化", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.25, ls=":")

    ax = axes[1]
    for i, (vname, off) in enumerate([("v4 两项都改", -.25), ("v6 混合(诊断)", 0.0)]):
        vals = [by_name[vname][t]["h2"]["bias"] * 100 for t, _ in tgts]
        ax.bar(x + off, vals, width=.25, label=labels[i],
               color=["#8fb8d8", "#c0392b"][i])
    ax.bar(x + .25, [out[t]["h2_bias"] * 100 for t, _ in tgts], width=.25,
           label=labels[2], color="#2e7d32")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(x, [n for _, n in tgts], fontsize=10)
    ax.set_ylabel("下半月平均偏差（%）")
    ax.set_title("B 申购偏差 +30%→+14%；赎回一直偏高", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.25, ls=":")

    ax = axes[2]
    pred, y = preds["purchase"]
    ax.plot(va_dates, y / 1e6, "o-", ms=3, lw=1.2, color="#1f6fb2", label="真实")
    ax.plot(va_dates, pred / 1e6, "s--", ms=2.8, lw=1.1, color="#2e7d32", label="自刷新预测")
    ax.axvline(REFRESH_DATE, color="gray", lw=1, ls=":")
    ax.set_title("C 自刷新的逐日预测（申购，万元/天）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")
    ax.tick_params(axis="x", rotation=45)

    fig.suptitle("自刷新：用模型自己预测的上半月水平当锚点，预测下半月（可部署）",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    fig_path = M._env.FIGS / "fig_self_refresh.png"
    fig.savefig(fig_path, dpi=130)
    print(f"图已写出 {fig_path}")


if __name__ == "__main__":
    main()
