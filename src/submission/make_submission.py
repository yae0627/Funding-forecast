"""阶段 4：生成 2014-09 的提交文件。

策略（来自阶段 3 的结论）：
  - 申购：**自刷新**两段式 —— 先用窗口模型预测 9/1~9/15，
          把预测值接到 8/31 后面拼成"合成历史"，算 as-of 9/15 的水平特征，
          再用 midmonth 模型预测 9/16~9/30；
  - 赎回：**单段** —— 刷新对它无效（阶段 3 §6），直接用窗口模型预测整月。

输出：
  submission/tc_comp_predict_table.csv   竞赛格式：report_date,purchase,redeem
                                         （逗号分隔，整数，单位分）
  reports/submission_check.json  自检结果与月度汇总
  reports/figures/fig_submission.png  9 月预测曲线

运行：python src/submission/make_submission.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models"), str(SRC / "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M  # noqa: I001
import train_lgbm as T

import build as B
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEN = {"purchase": "p_lvlwd28", "redeem": "r_lvlwd28"}
REFRESH = pd.Timestamp("2014-09-15")
SUB_DIR = SRC.parent / "submission"


def fit(d, target, tr):
    model = lgb.LGBMRegressor(**T.LGB_PARAMS)
    model.fit(d.loc[tr, d.attrs["feats"]],
              (d.loc[tr, target] / d.loc[tr, DEN[target]]).to_numpy())
    return model


def predict(d, model, target, rows) -> np.ndarray:
    ratio = np.clip(model.predict(d.loc[rows, d.attrs["feats"]]), 0, None)
    return ratio * d.loc[rows, DEN[target]].to_numpy()


def patch_levels(d: pd.DataFrame, rows: pd.Index, lvl: dict) -> None:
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

    dw, feats_w = T.prep(df_w, "coarse")
    dm, feats_m = T.prep(df_m, "coarse")
    dw.attrs["feats"], dm.attrs["feats"] = feats_w, feats_m

    tr_w = dw.index[dw.split == "train"]
    tr_m = dm.index[dm.split == "train"]
    test_idx = dw.index[dw.split == "test"]
    test_dates = dw.loc[test_idx, "report_date"]
    h1_mask = (test_dates.dt.day <= 15).to_numpy()
    h2_idx = test_idx[~h1_mask]

    # ---------- 第一段：窗口模型预测整月（同时给赎回用） ----------
    pred_month = {}
    for t in ("purchase", "redeem"):
        m_win = fit(dw, t, tr_w)
        pred_month[t] = predict(dw, m_win, t, test_idx)

    # ---------- 合成历史：真实到 8/31 + 预测的 9/1~9/15 ----------
    hist = daily.loc[:"2014-08-31", ["purchase", "redeem", "n_user"]].copy()
    h1_dates = test_dates[h1_mask].to_numpy()
    synth_rows = pd.DataFrame({
        "purchase": pred_month["purchase"][h1_mask],
        "redeem": pred_month["redeem"][h1_mask],
        "n_user": hist.n_user.iloc[-1],
    }, index=pd.DatetimeIndex(h1_dates))
    synth = pd.concat([hist, synth_rows])
    lvl = B.level_features(synth, REFRESH)

    # ---------- 第二段：用合成锚点预测 9/16~9/30（申购） ----------
    d2 = dw.loc[h2_idx].copy()
    d2.attrs["feats"] = feats_w
    patch_levels(d2, d2.index, lvl)
    d2["asof_date"] = REFRESH
    d2["days_since_asof"] = (d2.report_date - REFRESH).dt.days

    m_mid = fit(dm, "purchase", tr_m)
    pred_p_h2 = predict(d2, m_mid, "purchase", d2.index)

    # ---------- 合成整月预测 ----------
    purchase = np.concatenate([pred_month["purchase"][h1_mask], pred_p_h2])
    redeem = pred_month["redeem"]

    # ---------- 趋势修正（滚动验证：仅申购、截断到 ±5%） ----------
    # 依据：2014-05~08 四个滚动窗口，申购动量全为负、模型系统性偏高，
    #       pred ×(1+α·mom) 把平均 MRPE 从 0.255 降到 0.214（α=1.5, 仅 GBM）。
    #       但 2014-01/02（动量 > +0.25）该修正会放大误差，因此截断到 [0.95, 1.05]。
    # 赎回：滚动验证里任何 α 都变差，不修正。
    mom = float(dw.loc[test_idx[0], "p_mom7_28"])
    trend_factor = float(np.clip(1 + 1.0 * mom, 0.95, 1.05))
    purchase = purchase * trend_factor
    print(f"  趋势修正：8/31 申购动量 {mom:+.3f} → 系数 {trend_factor:.3f}（截断 ±5%）")

    # ---------- 汇总（模型原始输出） ----------
    raw = pd.DataFrame({
        "report_date": test_dates.dt.strftime("%Y%m%d").astype(int).to_numpy(),
        "purchase": np.clip(purchase, 0, None),
        "redeem": np.clip(redeem, 0, None),
    })

    # ---------- 结构修正（阶段 4 问题诊断 §综合，方案 B 的一半） ----------
    # 只有两类"证据相对干净"的调整：中秋 9/6~9/8、国庆尾 9/30。
    # 赎回不做常数校正（滚动回测证明偏差不稳定）。
    ADJUST = {
        "20140906": (0.90, 1.00),   # 中秋 第1天（周六，本就低）
        "20140907": (0.90, 0.95),   # 中秋 第2天（周日）
        "20140908": (0.50, 0.55),   # 中秋当天（周一，工作日节中约 0.4~0.6）
        "20140930": (0.70, 0.80),   # 国庆前最后一天（2013 申购 0.29、赎回 0.66，取保守值）
    }
    sub = raw.copy()
    for d, (fp, fr) in ADJUST.items():
        m = sub.report_date == int(d)
        sub.loc[m, "purchase"] = sub.loc[m, "purchase"] * fp
        sub.loc[m, "redeem"] = sub.loc[m, "redeem"] * fr
    sub[["purchase", "redeem"]] = sub[["purchase", "redeem"]].round().astype("int64")
    raw[["purchase", "redeem"]] = raw[["purchase", "redeem"]].round().astype("int64")

    # ---------- 自检 ----------
    checks = {}
    checks["rows_30"] = len(sub) == 30
    checks["date_contiguous"] = bool(
        (pd.to_datetime(sub.report_date.astype(str)) ==
         pd.date_range("2014-09-01", "2014-09-30")).all())
    checks["no_nan"] = bool(sub[["purchase", "redeem"]].notna().all().all())
    checks["non_negative"] = bool((sub[["purchase", "redeem"]] >= 0).all().all())
    checks["integer_dtype"] = all(str(t).startswith("int") for t in sub.dtypes[1:])

    recent = daily.tail(90)
    checks["magnitude_ok"] = bool(
        sub.purchase.between(recent.purchase.median() * 0.3,
                             recent.purchase.median() * 2.5).all()
        and sub.redeem.between(recent.redeem.median() * 0.3,
                              recent.redeem.median() * 2.5).all())

    aug = daily.loc["2014-08-01":"2014-08-31"]
    summary = {
        "purchase_total_wan": float(sub.purchase.sum() / 1e6),
        "redeem_total_wan": float(sub.redeem.sum() / 1e6),
        "purchase_mean_wan": float(sub.purchase.mean() / 1e6),
        "redeem_mean_wan": float(sub.redeem.mean() / 1e6),
        "aug_purchase_mean_wan": float(aug.purchase.mean() / 1e6),
        "aug_redeem_mean_wan": float(aug.redeem.mean() / 1e6),
        "raw_purchase_mean_wan": float(raw.purchase.mean() / 1e6),
        "raw_redeem_mean_wan": float(raw.redeem.mean() / 1e6),
    }
    summary["purchase_vs_aug"] = summary["purchase_mean_wan"] / summary["aug_purchase_mean_wan"] - 1
    summary["redeem_vs_aug"] = summary["redeem_mean_wan"] / summary["aug_redeem_mean_wan"] - 1

    SUB_DIR.mkdir(exist_ok=True)
    out_csv = SUB_DIR / "tc_comp_predict_table.csv"
    raw_csv = SUB_DIR / "tc_comp_predict_table_raw.csv"
    # 官方样例 comp_predict_table.csv **没有表头**，第一行就是数据；必须一致，否则评测解析失败
    sub.to_csv(out_csv, index=False, header=False, encoding="utf-8")
    raw.to_csv(raw_csv, index=False, header=False, encoding="utf-8")

    # ---- 文件级检查：直接读原始字节，确保和样例文件同格式 ----
    content = out_csv.read_bytes()
    first_line = content.split(b"\r\n")[0].decode("utf-8", "ignore")
    checks["no_header"] = bool(first_line[:1].isdigit())
    checks["no_bom"] = not content.startswith(b"\xef\xbb\xbf")
    checks["line_count_30"] = len([ln for ln in content.splitlines() if ln.strip()]) == 30
    checks["three_fields_each_line"] = all(
        ln.count(b",") == 2 for ln in content.splitlines() if ln.strip())

    print("=" * 72)
    print("提交文件自检")
    print("=" * 72)
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\n  文件：{out_csv}")
    print(f"  申购：修正后日均 {summary['purchase_mean_wan']:.0f} 万元"
          f"（原始 {summary['raw_purchase_mean_wan']:.0f}），"
          f"8 月 {summary['aug_purchase_mean_wan']:.0f} → {summary['purchase_vs_aug']:+.1%}")
    print(f"  赎回：修正后日均 {summary['redeem_mean_wan']:.0f} 万元"
          f"（原始 {summary['raw_redeem_mean_wan']:.0f}），"
          f"8 月 {summary['aug_redeem_mean_wan']:.0f} → {summary['redeem_vs_aug']:+.1%}")

    report = {"checks": checks, "summary": summary,
              "strategy": {"purchase": "self-refresh (window 1-15, midmonth 16-30)",
                           "redeem": "window single-stage"},
              "calendar_adjustments": {d: {"purchase": fp, "redeem": fr}
                                       for d, (fp, fr) in ADJUST.items()},
              "head": sub.head(3).to_dict("records"),
              "tail": sub.tail(3).to_dict("records")}
    (_p := M._env.REPORTS / "submission_check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  自检报告：{_p}")

    # ---------- 作图 ----------
    M._env.use_cjk_font()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.4))
    dates = pd.to_datetime(sub.report_date.astype(str))
    for ax, col, name, color in [(axes[0], "purchase", "申购", "#1f6fb2"),
                                 (axes[1], "redeem", "赎回", "#d1495b")]:
        ax.plot(dates, raw[col] / 1e6, ":", lw=1.2, color="#999999", label="模型原始输出")
        ax.plot(dates, sub[col] / 1e6, "-o", ms=3.5, lw=1.6, color=color, label="结构修正后")
        ax.axhline(aug[col].mean() / 1e6, color="gray", ls="--", lw=1, label="8 月日均")
        ax.axvline(REFRESH, color="#2e7d32", ls=":", lw=1)
        ax.set_title(f"9 月{name}预测（万元/天）", fontsize=11)
        ax.grid(alpha=.25, ls=":")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=45)
    axes[0].text(REFRESH, axes[0].get_ylim()[1] * .95, " 自刷新切换点", fontsize=8,
                 color="#2e7d32")
    fig.suptitle("2014-09 提交预测：自刷新 + 中秋/国庆尾结构修正", fontsize=13, y=1.0)
    fig.tight_layout()
    fig_path = M._env.FIGS / "fig_submission.png"
    fig.savefig(fig_path, dpi=130)
    print(f"  图：{fig_path}")

    if not all(checks.values()):
        raise SystemExit("自检未全部通过，请检查上面的 FAIL 项")


if __name__ == "__main__":
    main()
