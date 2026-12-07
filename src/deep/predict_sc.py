"""用"城市 × 余额档"（28 目标）的 iTransformer 生成 9 月预测，并与当前提交对比。

训练：窗口结束日 ≤ 2014-07-31（31 天视野落在已知区间）
预测：窗口结束于 2014-08-31，输出 9/1~9/30（分群预测后加总）

运行：python src/deep/predict_sc.py
输出：submission/sc_deep_predict_table.csv、reports/sc_sep.json、figures/fig_sc_vs_gbm.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M  # noqa: I001

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_LEN, PRED_LEN = 56, 31
D_MODEL, LAYERS, HEADS, DROPOUT = 32, 2, 4, 0.25
EPOCHS, PATIENCE, LR, BATCH, SEED = 300, 30, 1e-3, 32, 42
CAL = ["wd_sin", "wd_cos", "is_weekend", "dte_norm", "ph_pre3", "ph_during", "ph_post"]


def set_seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


class iTransformer(nn.Module):
    def __init__(self, n_ch):
        super().__init__()
        self.embed = nn.Linear(SEQ_LEN, D_MODEL)
        layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, D_MODEL * 2,
                                           DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(D_MODEL)
        self.proj = nn.Linear(D_MODEL, PRED_LEN)

    def forward(self, x):
        return self.proj(self.norm(self.encoder(self.embed(x))))


def train(model, Xtr, Ytr, Xva, Yva, n_out):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    best, state, bad = 1e9, None, 0
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xt[b])[:, :n_out, :], Yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv)[:, :n_out, :], Yv).item()
        if v < best - 1e-5:
            best, state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, best


def build(df, targets, ends, require_y=True):
    cols = list(targets) + CAL
    arr = df[cols].to_numpy(np.float32)
    idx = {d: i for i, d in enumerate(df.index)}
    X, Y = [], []
    for d in ends:
        i = idx.get(d)
        if i is None or i - SEQ_LEN + 1 < 0:
            continue
        x = arr[i - SEQ_LEN + 1:i + 1].T
        if require_y:
            if i + PRED_LEN >= len(df):
                continue
            y = arr[i + 1:i + 1 + PRED_LEN, :len(targets)].T
            if np.isnan(y).any():
                continue
            Y.append(y)
        X.append(x)
    return (np.stack(X), np.stack(Y)) if require_y else (np.stack(X), None)


def main():
    total = pd.read_csv(M._env.PROCESSED / "deep_panel.csv", index_col=0, parse_dates=True)
    seg = pd.read_csv(M._env.PROCESSED / "segment_city_daily.csv", index_col=0, parse_dates=True)
    p_cols = [c for c in seg.columns if c.startswith("p_")]
    r_cols = [c for c in seg.columns if c.startswith("r_")]
    targets = p_cols + r_cols
    df = total[CAL + ["purchase", "redeem"]].join(seg, how="left")
    numeric = np.array([c not in CAL for c in targets + CAL])

    train_end = pd.Timestamp("2014-07-31")
    pred_from = pd.Timestamp("2014-08-31")
    cand = [d for d in df.index if d <= train_end]
    cut = cand[int(len(cand) * 0.88)]
    Xtr, Ytr = build(df, targets, [d for d in cand if d <= cut])
    Xva, Yva = build(df, targets, [d for d in cand if d > cut])
    Xte, _ = build(df, targets, [pred_from], require_y=False)
    print(f"训练窗口 {len(Xtr)}，内层验证 {len(Xva)}，预测窗口 1 个（8/31）")

    def inorm(X):
        Xn = X.copy()
        mu = X[:, numeric, :].mean(axis=2, keepdims=True)
        sd = X[:, numeric, :].std(axis=2, keepdims=True) + 1e-6
        Xn[:, numeric, :] = (X[:, numeric, :] - mu) / sd
        return Xn

    n_t = len(targets)
    mu_tr = Xtr[:, :n_t, :].mean(axis=2, keepdims=True)
    sd_tr = Xtr[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6
    mu_va = Xva[:, :n_t, :].mean(axis=2, keepdims=True)
    sd_va = Xva[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6
    mu_te = Xte[:, :n_t, :].mean(axis=2, keepdims=True)
    sd_te = Xte[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6

    set_seed()
    model, best = train(iTransformer(len(targets) + len(CAL)),
                        inorm(Xtr), (Ytr - mu_tr) / sd_tr,
                        inorm(Xva), (Yva - mu_va) / sd_va, n_t)
    print(f"训练完成：内层 L1 {best:.3f}")
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(inorm(Xte)))[0, :n_t, :].numpy()
    pred = np.clip(out * sd_te[0] + mu_te[0], 0, None)

    n_p = len(p_cols)
    purchase = pred[:n_p].sum(0)[:30]
    redeem = pred[n_p:].sum(0)[:30]
    dates = pd.date_range("2014-09-01", periods=30, freq="D")
    sc = pd.DataFrame({
        "report_date": dates.strftime("%Y%m%d").astype(int),
        "purchase": np.rint(purchase).astype("int64"),
        "redeem": np.rint(redeem).astype("int64"),
    })
    path = Path(SRC).parent / "submission" / "sc_deep_predict_table.csv"
    sc.to_csv(path, index=False, header=False, encoding="utf-8")

    current = pd.read_csv(Path(SRC).parent / "submission" / "tc_comp_predict_table.csv",
                      header=None, names=["report_date", "purchase", "redeem"])
    aug = pd.read_csv(M._env.PROCESSED / "daily.csv", parse_dates=["report_date"])
    aug = aug[(aug.report_date >= "2014-08-01") & (aug.report_date <= "2014-08-31")]

    print("\n9 月预测对比（日均，万元）")
    for name, d in (("当前提交", current), ("SC 深度", sc)):
        print(f"  {name:<12} 申购 {d.purchase.mean() / 1e6:6.0f}  赎回 {d.redeem.mean() / 1e6:6.0f}")
    print(f"  {'8 月实际':<12} 申购 {aug.purchase.mean() / 1e6:6.0f}  赎回 {aug.redeem.mean() / 1e6:6.0f}")
    corr_p = np.corrcoef(current.purchase, sc.purchase)[0, 1]
    corr_r = np.corrcoef(current.redeem, sc.redeem)[0, 1]
    print(f"\n两版逐日相关：申购 {corr_p:.3f}，赎回 {corr_r:.3f}")

    print("\n分周对比（万元/天）")
    for name, d in (("当前提交", current), ("SC", sc)):
        dd = d.copy()
        dd["wd"] = pd.to_datetime(dd.report_date.astype(str)).dt.dayofweek
        wk = dd.groupby("wd")[["purchase", "redeem"]].mean() / 1e6
        print(f"  {name}: " + " | ".join(f"{int(i)}:{v.purchase:.0f}/{v.redeem:.0f}"
                                        for i, v in wk.iterrows()))

    (M._env.REPORTS / "sc_sep.json").write_text(json.dumps({
        "mean_wan": {"purchase": float(sc.purchase.mean() / 1e6),
                     "redeem": float(sc.redeem.mean() / 1e6)},
        "corr_with_submission": {"purchase": float(corr_p), "redeem": float(corr_r)},
        "inner_l1": float(best),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写出 {path}")

    # ---------- 对比图 ----------
    M._env.use_cjk_font()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    dates = pd.to_datetime(sc.report_date.astype(str))
    for ax, col, name, color in [(axes[0], "purchase", "申购", "#1f6fb2"),
                                 (axes[1], "redeem", "赎回", "#d1495b")]:
        ax.plot(dates, current[col] / 1e6, "-o", ms=3.2, lw=1.4, color="#999999", label="当前提交")
        ax.plot(dates, sc[col] / 1e6, "-s", ms=3.2, lw=1.5, color=color, label="SC 深度")
        ax.axhline(aug[col].mean() / 1e6, color="black", ls="--", lw=.9, label="8 月日均")
        ax.set_title(f"9 月{name}：两版对比（万元/天）", fontsize=11)
        ax.grid(alpha=.25, ls=":")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("城市×余额档 iTransformer 的 9 月预测 vs 当前提交", fontsize=13, y=1.0)
    fig.tight_layout()
    fig_path = M._env.FIGS / "fig_sc_vs_gbm.png"
    fig.savefig(fig_path, dpi=130)
    print(f"图已写出 {fig_path}")


if __name__ == "__main__":
    main()
