"""阶段 3 第一次训练：LightGBM + 2014-08 验证。

设计（为什么不是直接对原始金额回归）：
  阶段 1 已经证明"水平会漂移、形状很稳定"，所以让模型学**形状倍率**：
      目标 = 当日值 / as-of 的 28 日均值   （scale-free）
      预测 = 模型输出 × 同一个 28 日均值
  这样做有两个好处：
    1. 树模型不用外推绝对水平（它本来也不擅长）；
    2. 训练/验证/预测的"水平"都由同一个 as-of 快照提供，口径一致。

参考基线：**星期几倍率**（在训练集上按 weekday 求平均倍率，再乘回去）。
它没有特征、没有参数，用来判断 LightGBM 到底有没有学到东西。

运行：python src/models/train_lgbm.py
输出：reports/lgbm_valid.json、reports/figures/fig_lgbm_valid.png
"""
from __future__ import annotations

import json

import common as M  # noqa: I001  —— 先导入它，顺带把 .pylibs 注入 sys.path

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


def denom_col(target: str) -> str:
    return "p_lvl28" if target == "purchase" else "r_lvl28"


def main() -> None:
    df = M.load_features()
    _, _, feats_all = M.split_xy(df, "purchase")

    # window 模式下 days_since_asof ≡ dom（as-of 恒为上月最后一天），完全共线，去掉
    drop = {"days_since_asof"}

    results = {}
    preds = {}
    for target in ("purchase", "redeem"):
        den = denom_col(target)
        tr, va, feats = M.split_xy(df, target)
        feats = [c for c in feats if c not in drop]

        # 目标：形状倍率（scale-free）
        y_tr = (tr[target] / tr[den]).to_numpy()
        y_va = (va[target] / va[den]).to_numpy()

        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(tr[feats], y_tr)
        ratio_pred = np.clip(model.predict(va[feats]), 0, None)
        pred = ratio_pred * va[den].to_numpy()

        # 参考基线：星期几倍率（只用训练集估计）
        wd_factor = pd.Series(y_tr, index=tr.weekday.astype(int)).groupby(level=0).mean()
        base_ratio = va.weekday.astype(int).map(wd_factor).to_numpy()
        base_pred = base_ratio * va[den].to_numpy()

        results[target] = {
            "lgbm": M.report("lgbm", va[target].to_numpy(), pred),
            "weekday_mean": M.report("weekday_mean", va[target].to_numpy(), base_pred),
        }
        preds[target] = (pred, base_pred, va)

        imp = pd.Series(model.feature_importances_, index=feats).nlargest(8)
        print(f"\n[{target}] 特征重要性 top8")
        print(imp.to_string())

    # ---- 汇总 ----
    print("\n" + "=" * 72)
    print("2014-08 验证（31 天，单位：相对误差）")
    print("=" * 72)
    print(f"{'模型':<16}{'申购 MRPE':>12}{'赎回 MRPE':>12}{'加权误差':>12}"
          f"{'>0.3 占比':>12}")
    for kind, label in [("weekday_mean", "星期几均值"), ("lgbm", "LightGBM")]:
        p, r = results["purchase"][kind], results["redeem"][kind]
        w = 0.45 * p["mrpe"] + 0.55 * r["mrpe"]
        print(f"{label:<16}{p['mrpe']:>12.4f}{r['mrpe']:>12.4f}{w:>12.4f}"
              f"{(p['share_over_0.3'] + r['share_over_0.3']) / 2:>12.1%}")

    print("\n逐日观察（LightGBM）:")
    va = preds["purchase"][2]
    ep = M.rel_error(va.purchase.to_numpy(), preds["purchase"][0])
    er = M.rel_error(va.redeem.to_numpy(), preds["redeem"][0])
    daily = pd.DataFrame({"date": va.report_date.dt.strftime("%m-%d"),
                          "weekday": va.weekday.astype(int),
                          "purchase_err": ep, "redeem_err": er})
    print("  误差最大的 5 天:")
    print(daily.nlargest(5, "purchase_err")[["date", "weekday", "purchase_err"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("  误差最小的 5 天:")
    print(daily.nsmallest(5, "purchase_err")[["date", "weekday", "purchase_err"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    out = {
        "valid_window": "2014-08-01 ~ 2014-08-31",
        "results": results,
        "weighted": {
            "weekday_mean": 0.45 * results["purchase"]["weekday_mean"]["mrpe"]
            + 0.55 * results["redeem"]["weekday_mean"]["mrpe"],
            "lgbm": 0.45 * results["purchase"]["lgbm"]["mrpe"]
            + 0.55 * results["redeem"]["lgbm"]["mrpe"],
        },
    }
    (_env_path := M._env.REPORTS / "lgbm_valid.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已写出 {_env_path}")

    # ---- 作图 ----
    M._env.use_cjk_font()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 7.8))
    for row, target in enumerate(("purchase", "redeem")):
        pred, base, va = preds[target]
        ax = axes[row, 0]
        ax.plot(va.report_date, va[target] / 1e6, "o-", ms=3.2, lw=1.3,
                color="#1f6fb2", label="真实")
        ax.plot(va.report_date, pred / 1e6, "s--", ms=3.0, lw=1.2,
                color="#d1495b", label="LightGBM")
        ax.plot(va.report_date, base / 1e6, ":", lw=1.0, color="#777777",
                label="星期几均值")
        name = "申购" if target == "purchase" else "赎回"
        ax.set_title(f"{name}：2014-08 验证（万元/天）", fontsize=11)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=.25, ls=":")

        ax = axes[row, 1]
        err = M.rel_error(va[target].to_numpy(), pred)
        colors = ["#c0392b" if e > 0.3 else "#5b8db8" for e in err]
        ax.bar(va.report_date, err, color=colors, width=0.8)
        ax.axhline(0.3, color="black", ls="--", lw=0.8, alpha=.7)
        ax.set_title(f"{name}：逐日相对误差（红线 = 0.3 得 0 分门槛）", fontsize=11)
        ax.set_ylim(0, max(0.35, float(err.max()) * 1.05))
        ax.grid(axis="y", alpha=.25, ls=":")

    for ax in axes[1]:
        ax.tick_params(axis="x", rotation=45)
    w_l = out["weighted"]["lgbm"]
    w_b = out["weighted"]["weekday_mean"]
    fig.suptitle(f"LightGBM 首次训练 · 2014-08 验证｜加权误差 {w_l:.3f}"
                 f"（星期几均值基线 {w_b:.3f}）", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = M._env.FIGS / "fig_lgbm_valid.png"
    fig.savefig(path, dpi=130)
    print(f"图已写出 {path}")


if __name__ == "__main__":
    main()
