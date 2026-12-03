"""阶段 3：LightGBM 对照实验（2×2 因子设计）。

两个改动：
  A. 分母：lvl28（28 天均值） → lvlwd28（同星期几中位数）
     —— 让倍率天然去掉周内效应，模型不必再学"周六乘 0.67"
  B. 月内位置：保留 dom/dte 连续值 → 去掉 dom，dte 粗分三箱
     —— 削弱"月内趋势"被当成"月末规律"的伪关联

四个组合（其余设置完全相同：同一份特征表、同一切分、同一组超参）：
  v1 基准        : lvl28   + raw
  v2 只换分母    : lvlwd28 + raw
  v3 只改月内位置 : lvl28   + coarse
  v4 两项都改    : lvlwd28 + coarse

运行：python src/models/train_lgbm.py
输出：reports/lgbm_compare.json、reports/figures/fig_lgbm_compare.png
"""
from __future__ import annotations

import json

import common as M  # noqa: I001  —— 先导入，顺带把 .pylibs 注入 sys.path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

DENOMS = {
    "lvl28": {"purchase": "p_lvl28", "redeem": "r_lvl28"},
    "lvlwd28": {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"},
}

VARIANTS = [
    ("v1 基准", "lvl28", "raw"),
    ("v2 只换分母", "lvlwd28", "raw"),
    ("v3 只改月内位置", "lvl28", "coarse"),
    ("v4 两项都改", "lvlwd28", "coarse"),
]

BASE_DROP = {"report_date", "split", "asof_date", "purchase", "redeem",
             "days_since_asof"}          # 与 dom 完全共线，去掉


def prep(df: pd.DataFrame, feat_mode: str) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    drop = set(BASE_DROP)
    if feat_mode == "coarse":
        d["dte_bin"] = pd.cut(d.dte, [-1, 4, 10, 31],
                              labels=["月末5天", "月中", "上旬"]).astype("category")
        # 连续月内位置全部去掉（含与"月末5天"完全重复的 is_month_last5）
        drop |= {"dom", "dte", "is_month_last5"}
    feats = [c for c in d.columns if c not in drop]
    return d, feats


def fit_predict(d: pd.DataFrame, target: str, den: str, feats: list[str],
                tr: pd.Index, va: pd.Index) -> np.ndarray:
    xtr, xva = d.loc[tr, feats], d.loc[va, feats]
    ytr = (d.loc[tr, target] / d.loc[tr, den]).to_numpy()

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(xtr, ytr)
    ratio = np.clip(model.predict(xva), 0, None)
    return ratio * d.loc[va, den].to_numpy(), model


def err_stats(y: np.ndarray, p: np.ndarray, mask: np.ndarray | None = None) -> float:
    e = M.rel_error(y, p)
    return float(e[mask].mean()) if mask is not None else float(e.mean())


def main() -> None:
    df = M.load_features()
    tr = df[df.split == "train"].index
    va = df[df.split == "valid"].index
    va_wd = df.loc[va, "weekday"].astype(int).to_numpy()
    is_weekend = va_wd >= 5
    early_mask = np.arange(len(va)) < 20        # 8/1~8/20
    late_mask = ~early_mask                     # 8/21~8/31

    y_true = {t: df.loc[va, t].to_numpy() for t in ("purchase", "redeem")}

    # 参考基线：星期几均值（与之前一致）
    baseline = {}
    for t in ("purchase", "redeem"):
        _, va_f, _ = M.split_xy(df, t)
        wd_factor = (df.loc[tr, t] / df.loc[tr, "p_lvl28" if t == "purchase" else "r_lvl28"]) \
            .groupby(df.loc[tr, "weekday"].astype(int)).mean()
        base = (df.loc[va, "weekday"].astype(int).map(wd_factor).to_numpy()
                * df.loc[va, "p_lvl28" if t == "purchase" else "r_lvl28"].to_numpy())
        baseline[t] = base

    rows = []
    preds = {}
    for name, den_key, feat_mode in VARIANTS:
        d, feats = prep(df, feat_mode)
        p_pred, m_p = fit_predict(d, "purchase", DENOMS[den_key]["purchase"], feats, tr, va)
        r_pred, m_r = fit_predict(d, "redeem", DENOMS[den_key]["redeem"], feats, tr, va)
        preds[name] = (p_pred, r_pred)

        rec = {"variant": name, "denom": den_key, "features": feat_mode}
        for t, pred in (("purchase", p_pred), ("redeem", r_pred)):
            rec[t] = M.report(t, y_true[t], pred)
            rec[t]["weekend_mrpe"] = err_stats(y_true[t], pred, is_weekend)
            rec[t]["weekday_mrpe"] = err_stats(y_true[t], pred, ~is_weekend)
            rec[t]["early_mrpe"] = err_stats(y_true[t], pred, early_mask)
            rec[t]["late_mrpe"] = err_stats(y_true[t], pred, late_mask)
        rec["weighted"] = 0.45 * rec["purchase"]["mrpe"] + 0.55 * rec["redeem"]["mrpe"]
        rows.append(rec)

    base_w = 0.45 * M.rel_error(y_true["purchase"], baseline["purchase"]).mean() \
        + 0.55 * M.rel_error(y_true["redeem"], baseline["redeem"]).mean()

    # ---------------- 打印对照表 ----------------
    print("=" * 96)
    print("2014-08 验证（31 天）· 2×2 对照实验")
    print("=" * 96)
    print(f"{'变体':<14}{'申购':>8}{'赎回':>8}{'加权':>8}"
          f"{'申购-周末':>10}{'申购-工作日':>12}{'申购-前20':>10}{'申购-后11':>10}")
    print(f"{'星期几均值':<14}{'':>8}{'':>8}{base_w:>8.3f}"
          f"{'':>10}{'':>12}{'':>10}{'':>10}")
    for r in rows:
        p = r["purchase"]
        print(f"{r['variant']:<14}{p['mrpe']:>8.3f}{r['redeem']['mrpe']:>8.3f}"
              f"{r['weighted']:>8.3f}{p['weekend_mrpe']:>10.3f}"
              f"{p['weekday_mrpe']:>12.3f}{p['early_mrpe']:>10.3f}{p['late_mrpe']:>10.3f}")

    out = {"baseline_weighted": base_w, "variants": rows}
    path = M._env.REPORTS / "lgbm_compare.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已写出 {path}")

    # ---------------- 作图 ----------------
    M._env.use_cjk_font()
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4))

    # A 加权误差
    ax = axes[0, 0]
    labels = ["星期几均值"] + [r["variant"] for r in rows]
    vals = [base_w] + [r["weighted"] for r in rows]
    colors = ["#999999"] + ["#1f6fb2", "#4a90c2", "#4a90c2", "#c0392b"]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=.62)
    for i, v in enumerate(vals):
        ax.text(i, v + .006, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals)), labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("加权相对误差（越小越好）")
    ax.set_title("A 加权误差：两个改动叠加后最优", fontsize=11)
    ax.grid(axis="y", alpha=.25, ls=":")

    # B 周末 vs 工作日（申购）
    ax = axes[0, 1]
    v1, v4 = rows[0]["purchase"], rows[-1]["purchase"]
    x = np.arange(2)
    ax.bar(x - .18, [v1["weekend_mrpe"], v1["weekday_mrpe"]], width=.36,
           color="#8fb8d8", label="v1 基准")
    ax.bar(x + .18, [v4["weekend_mrpe"], v4["weekday_mrpe"]], width=.36,
           color="#c0392b", label="v4 两项都改")
    ax.set_xticks(x, ["周末（周六/周日）", "工作日"], fontsize=10)
    ax.set_ylabel("申购 MRPE")
    ax.set_title("B 周末误差：v1 高估最严重处被显著压低", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, ls=":")

    # C 前 20 天 vs 后 11 天（申购）
    ax = axes[1, 0]
    ax.bar(x - .18, [v1["early_mrpe"], v1["late_mrpe"]], width=.36,
           color="#8fb8d8", label="v1 基准")
    ax.bar(x + .18, [v4["early_mrpe"], v4["late_mrpe"]], width=.36,
           color="#c0392b", label="v4 两项都改")
    ax.set_xticks(x, ["8/1~8/20", "8/21~8/31"], fontsize=10)
    ax.set_ylabel("申购 MRPE")
    ax.set_title("C 月末段误差：伪关联被削弱", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, ls=":")

    # D v4 的逐日预测
    ax = axes[1, 1]
    v = df.loc[va]
    ax.plot(v.report_date, y_true["purchase"] / 1e6, "o-", ms=3, lw=1.2,
            color="#1f6fb2", label="申购-真实")
    ax.plot(v.report_date, preds["v4 两项都改"][0] / 1e6, "s--", ms=2.8, lw=1.1,
            color="#c0392b", label="申购-预测")
    ax.plot(v.report_date, y_true["redeem"] / 1e6, "o-", ms=2.6, lw=1.0,
            color="#6aa84f", alpha=.8, label="赎回-真实")
    ax.plot(v.report_date, preds["v4 两项都改"][1] / 1e6, "s--", ms=2.4, lw=1.0,
            color="#e69138", alpha=.85, label="赎回-预测")
    ax.set_title("D v4 的逐日预测 vs 真实（万元/天）", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.25, ls=":")
    ax.tick_params(axis="x", rotation=45)

    fig.suptitle("LightGBM 对照实验：换分母（去周内效应）+ 月内位置粗分箱（去伪关联）",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = M._env.FIGS / "fig_lgbm_compare.png"
    fig.savefig(fig_path, dpi=130)
    print(f"图已写出 {fig_path}")


if __name__ == "__main__":
    main()
