"""阶段 3：LightGBM 对照实验（含"月中刷新锚点"诊断）。

变体：
  v1 基准        : 分母 lvl28   + 连续月内位置（dom/dte）
  v2 只换分母    : 分母 lvlwd28 + 连续月内位置
  v3 只改月内位置 : 分母 lvl28   + 月内位置粗分箱
  v4 两项都改    : 分母 lvlwd28 + 月内位置粗分箱      （上一轮的最优）
  v5 月中刷新    : v4 + as-of 在月中从"上月末"切到"当月 15 日"
                  —— **只能离线诊断**：9 月没有 9/15 的真实数据，
                     所以这一步无法用于正式提交，只用来量化"水平过期"的代价。

为了保证可比，所有变体都用同一批训练日期（window 表的 train 行）与同一个 8 月验证集。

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
    n_jobs=2,  # 日级训练只有几百行
    verbose=-1,
)

DENOMS = {
    "lvl28": {"purchase": "p_lvl28", "redeem": "r_lvl28"},
    "lvlwd28": {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"},
}

# (名称, 特征表, 分母, 月内位置模式)
VARIANTS = [
    ("v1 基准", "window", "lvl28", "raw"),
    ("v2 只换分母", "window", "lvlwd28", "raw"),
    ("v3 只改月内位置", "window", "lvl28", "coarse"),
    ("v4 两项都改", "window", "lvlwd28", "coarse"),
    ("v5 月中刷新", "midmonth", "lvlwd28", "coarse"),
]

BASE_DROP = {"report_date", "split", "asof_date", "purchase", "redeem",
             "days_since_asof"}          # 与 dom 完全共线，去掉


def prep(df: pd.DataFrame, feat_mode: str) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    drop = set(BASE_DROP)
    if feat_mode == "coarse":
        d["dte_bin"] = pd.cut(d.dte, [-1, 4, 10, 31],
                              labels=["月末5天", "月中", "上旬"]).astype("category")
        drop |= {"dom", "dte", "is_month_last5"}
    feats = [c for c in d.columns if c not in drop]
    return d, feats


def fit_predict(d: pd.DataFrame, target: str, den: str, feats: list[str],
                tr: pd.Index, va: pd.Index) -> np.ndarray:
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(d.loc[tr, feats], (d.loc[tr, target] / d.loc[tr, den]).to_numpy())
    ratio = np.clip(model.predict(d.loc[va, feats]), 0, None)
    return ratio * d.loc[va, den].to_numpy()


def stats(y, p, mask=None) -> dict:
    e = M.rel_error(y, p)
    if mask is not None:
        return {"mrpe": float(e[mask].mean()),
                "bias": float(((p[mask] - y[mask]) / y[mask]).mean())}
    return {"mrpe": float(e.mean()),
            "median": float(np.median(e)),
            "p90": float(np.quantile(e, 0.9)),
            "over_0.3": float((e > 0.3).mean()),
            "bias": float(((p - y) / y).mean())}


def main() -> None:
    tabs = {m: M.load_features(m) for m in ("window", "midmonth")}
    ref = tabs["window"]
    train_dates = ref.loc[ref.split == "train", "report_date"]
    valid_dates = ref.loc[ref.split == "valid", "report_date"]

    rows, preds = [], {}
    for name, table, den_key, feat_mode in VARIANTS:
        df = tabs[table]
        d, feats = prep(df, feat_mode)
        tr = d.index[d.report_date.isin(train_dates)]      # 统一训练日期
        va = d.index[d.report_date.isin(valid_dates)]      # 统一验证日期
        va_dates = d.loc[va, "report_date"].reset_index(drop=True)

        rec = {"variant": name, "table": table, "denom": den_key, "features": feat_mode}
        for t in ("purchase", "redeem"):
            pred = fit_predict(d, t, DENOMS[den_key][t], feats, tr, va)
            y = d.loc[va, t].to_numpy()
            day = va_dates.dt.day.to_numpy()
            h1, h2 = day <= 15, day >= 16
            rec[t] = stats(y, pred)
            rec[t].update({
                "h1": stats(y, pred, h1), "h2": stats(y, pred, h2),
                "early20": stats(y, pred, np.arange(len(va)) < 20),
                "late11": stats(y, pred, np.arange(len(va)) >= 20),
            })
            if t == "purchase":
                preds[name] = (pred, y, va_dates)
            rec.setdefault("_pred", {})[t] = pred
            rec.setdefault("_y", {})[t] = y
        rec["weighted"] = 0.45 * rec["purchase"]["mrpe"] + 0.55 * rec["redeem"]["mrpe"]
        rows.append(rec)

    # v6：混合（诊断）—— 上半月用 v4 的预测、下半月用 v5 的预测。
    # 这才是"只换锚点、不动模型其余部分"的干净估计（v5 是重新训练的，顺带改了偏差）。
    v4, v5 = rows[3], rows[4]
    hy = {"variant": "v6 混合(诊断)", "table": "window+midmonth",
          "denom": "lvlwd28", "features": "coarse", "_pred": {}, "_y": {}}
    day = preds["v4 两项都改"][2].dt.day.to_numpy()
    for t in ("purchase", "redeem"):
        p = np.where(day <= 15, v4["_pred"][t], v5["_pred"][t])
        y = v4["_y"][t]
        h1, h2 = day <= 15, day >= 16
        hy[t] = stats(y, p)
        hy[t].update({"h1": stats(y, p, h1), "h2": stats(y, p, h2),
                      "early20": stats(y, p, np.arange(len(y)) < 20),
                      "late11": stats(y, p, np.arange(len(y)) >= 20)})
        hy["_pred"][t], hy["_y"][t] = p, y
    hy["weighted"] = 0.45 * hy["purchase"]["mrpe"] + 0.55 * hy["redeem"]["mrpe"]
    rows.append(hy)

    # 参考基线：星期几均值
    baseline = {}
    for t in ("purchase", "redeem"):
        den = DENOMS["lvl28"][t]
        trm = ref.split == "train"
        wd_factor = (ref.loc[trm, t] / ref.loc[trm, den]).groupby(
            ref.loc[trm, "weekday"].astype(int)).mean()
        vam = ref.split == "valid"
        base = (ref.loc[vam, "weekday"].astype(int).map(wd_factor).to_numpy()
                * ref.loc[vam, den].to_numpy())
        y = ref.loc[vam, t].to_numpy()
        baseline[t] = {"mrpe": float(M.rel_error(y, base).mean()),
                       "bias": float(((base - y) / y).mean())}
    base_w = 0.45 * baseline["purchase"]["mrpe"] + 0.55 * baseline["redeem"]["mrpe"]

    # ---------------- 打印 ----------------
    print("=" * 104)
    print("2014-08 验证 · v5 = v4 + 月中刷新锚点（仅诊断，不可用于 9 月提交）")
    print("=" * 104)
    print(f"{'变体':<16}{'申购':>7}{'赎回':>7}{'加权':>7}"
          f"{'申购H1':>8}{'申购H2':>8}{'偏差H1':>8}{'偏差H2':>8}")
    print(f"{'星期几均值':<16}{'':>7}{'':>7}{base_w:>7.3f}{'':>8}{'':>8}{'':>8}{'':>8}")
    for r in rows:
        p = r["purchase"]
        print(f"{r['variant']:<16}{p['mrpe']:>7.3f}{r['redeem']['mrpe']:>7.3f}"
              f"{r['weighted']:>7.3f}{p['h1']['mrpe']:>8.3f}{p['h2']['mrpe']:>8.3f}"
              f"{p['h1']['bias']:>8.1%}{p['h2']['bias']:>8.1%}")

    out = {"baseline": {"weighted": base_w, **baseline},
           "variants": [{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in rows]}
    path = M._env.REPORTS / "lgbm_compare.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已写出 {path}")

    # ---------------- 作图 ----------------
    M._env.use_cjk_font()
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4))
    names = [r["variant"] for r in rows]

    ax = axes[0, 0]
    vals = [base_w] + [r["weighted"] for r in rows]
    cols = ["#999999", "#1f6fb2", "#4a90c2", "#4a90c2", "#c0392b", "#7b3fa0"]
    ax.bar(range(len(vals)), vals, color=cols, width=.62)
    for i, v in enumerate(vals):
        ax.text(i, v + .005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals)), ["星期几均值"] + names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("加权相对误差")
    ax.set_title("A 加权误差：v4 → v5 的改善只来自下半月", fontsize=11)
    ax.grid(axis="y", alpha=.25, ls=":")

    v4, v5 = rows[3]["purchase"], rows[4]["purchase"]
    ax = axes[0, 1]
    x = np.arange(2)
    ax.bar(x - .18, [v4["h1"]["mrpe"], v4["h2"]["mrpe"]], width=.36,
           color="#8fb8d8", label="v4 月初锚点")
    ax.bar(x + .18, [v5["h1"]["mrpe"], v5["h2"]["mrpe"]], width=.36,
           color="#7b3fa0", label="v5 月中刷新")
    ax.set_xticks(x, ["上半月 8/1~8/15", "下半月 8/16~8/31"], fontsize=10)
    ax.set_ylabel("申购 MRPE")
    ax.set_title("B 只有下半月变好（上半月锚点相同，应基本不变）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, ls=":")

    ax = axes[1, 0]
    ax.bar(x - .18, [v4["h1"]["bias"] * 100, v4["h2"]["bias"] * 100], width=.36,
           color="#8fb8d8", label="v4")
    ax.bar(x + .18, [v5["h1"]["bias"] * 100, v5["h2"]["bias"] * 100], width=.36,
           color="#7b3fa0", label="v5")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(x, ["上半月", "下半月"], fontsize=10)
    ax.set_ylabel("平均偏差（%）")
    ax.set_title("C 系统性高估：下半月明显收窄", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.25, ls=":")

    ax = axes[1, 1]
    pred, y, dates = preds["v5 月中刷新"]
    ax.plot(dates, y / 1e6, "o-", ms=3, lw=1.2, color="#1f6fb2", label="申购-真实")
    ax.plot(dates, pred / 1e6, "s--", ms=2.8, lw=1.1, color="#7b3fa0", label="申购-预测")
    ax.axvline(pd.Timestamp("2014-08-15"), color="gray", lw=1, ls=":")
    ax.text(pd.Timestamp("2014-08-16"), ax.get_ylim()[1] * .92, "锚点在此切换",
            fontsize=8.5, color="gray")
    ax.set_title("D v5 的逐日预测（申购，万元/天）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=.25, ls=":")
    ax.tick_params(axis="x", rotation=45)

    fig.suptitle("LightGBM 对照：月中刷新锚点能削掉下半月的系统性高估（诊断用途，不可提交）",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = M._env.FIGS / "fig_lgbm_compare.png"
    fig.savefig(fig_path, dpi=130)
    print(f"图已写出 {fig_path}")


if __name__ == "__main__":
    main()
