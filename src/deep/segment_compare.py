"""对比三种分群粒度的多变量 iTransformer：
  S6   余额 6 档   → 12 个目标
  S10  余额 10 档  → 18 个目标（保留占比 ≥0.2% 的 9 档）
  SC   城市 × 5 档 → 28 个目标（保留占比 ≥0.5% 的 14 格）

评估：2014-05~08 四个月滚动，同一批可用窗口；把分群预测按"申购档/赎回档"分别加总回总量。

运行：python src/deep/segment_compare.py
输出：reports/segment_compare.json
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_LEN, PRED_LEN = 56, 31
D_MODEL, LAYERS, HEADS, DROPOUT = 32, 2, 4, 0.25
EPOCHS, PATIENCE, LR, BATCH, SEED = 300, 30, 1e-3, 32, 42
CAL = ["wd_sin", "wd_cos", "is_weekend", "dte_norm", "ph_pre3", "ph_during", "ph_post"]

SEGMENTS = {
    "S6 余额6档(12)": ("segment_daily.csv", None),
    "S10 余额10档(18)": ("segment10_daily.csv", None),
    "SC 城市×5档(28)": ("segment_city_daily.csv", None),
}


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
    return model


def build(df, targets, ends):
    cols = list(targets) + CAL
    arr = df[cols].to_numpy(np.float32)
    idx = {d: i for i, d in enumerate(df.index)}
    X, Y = [], []
    for d in ends:
        i = idx[d]
        X.append(arr[i - SEQ_LEN + 1:i + 1].T)
        Y.append(arr[i + 1:i + 1 + PRED_LEN, :len(targets)].T)
    return np.stack(X), np.stack(Y)


def mrpe(y, p):
    return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1.0)))


def run(total, seg, p_cols, r_cols, allowed):
    targets = p_cols + r_cols
    n_p = len(p_cols)
    df = total[CAL + ["purchase", "redeem"]].join(seg, how="left")
    numeric = np.array([c not in CAL for c in targets + CAL])

    recs = []
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        train_end = month_start - pd.Timedelta(days=32)
        pred_from = month_start - pd.Timedelta(days=1)
        cand = [d for d in df.index if d <= train_end]
        cut = cand[int(len(cand) * 0.88)]
        ends_tr = [d for d in cand if d <= cut and d in allowed]
        ends_va = [d for d in cand if d > cut and d in allowed]
        if pred_from not in allowed:
            continue
        Xtr, Ytr = build(df, targets, ends_tr)
        Xva, Yva = build(df, targets, ends_va)
        Xte, Yte = build(df, targets, [pred_from])
        if len(Xtr) < 60:
            continue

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
        model = train(iTransformer(len(targets) + len(CAL)),
                      inorm(Xtr), (Ytr - mu_tr) / sd_tr,
                      inorm(Xva), (Yva - mu_va) / sd_va, n_t)
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(inorm(Xte)))[0, :n_t, :].numpy()
        pred = np.clip(out * sd_te[0] + mu_te[0], 0, None)

        pred_t = np.vstack([pred[:n_p].sum(0), pred[n_p:].sum(0)])
        true_t = np.vstack([Yte[0][:n_p].sum(0), Yte[0][n_p:].sum(0)])
        recs.append({
            "month": month_start.strftime("%Y-%m"),
            "purchase": mrpe(true_t[0], pred_t[0]),
            "redeem": mrpe(true_t[1], pred_t[1]),
            "weighted": 0.45 * mrpe(true_t[0], pred_t[0]) + 0.55 * mrpe(true_t[1], pred_t[1]),
        })
    return recs


def allowed_dates(total):
    arr = total[CAL].to_numpy(float)
    ok = set()
    for i, d in enumerate(total.index):
        if i - SEQ_LEN + 1 < 0 or i + PRED_LEN >= len(total):
            continue
        if np.isnan(arr[i - SEQ_LEN + 1:i + PRED_LEN + 1]).any():
            continue
        ok.add(d)
    return ok


def main():
    total = pd.read_csv(M._env.PROCESSED / "deep_panel.csv", index_col=0, parse_dates=True)
    allowed = allowed_dates(total)
    print(f"可用窗口 {len(allowed)} 个")

    out = {}
    for name, (fname, _) in SEGMENTS.items():
        seg = pd.read_csv(M._env.PROCESSED / fname, index_col=0, parse_dates=True)
        p_cols = [c for c in seg.columns if c.startswith("p_")]
        r_cols = [c for c in seg.columns if c.startswith("r_")]
        print(f"\n[{name}] 目标 {len(p_cols)} + {len(r_cols)}")
        recs = run(total, seg, p_cols, r_cols, allowed)
        out[name] = recs
        for r in recs:
            print(f"  {r['month']}  申购 {r['purchase']:.3f} 赎回 {r['redeem']:.3f} "
                  f"加权 {r['weighted']:.3f}")
        if recs:
            print(f"  平均加权 {np.mean([r['weighted'] for r in recs]):.3f}")

    print("\n" + "=" * 72)
    print(f"{'分群粒度':<22}{'目标数':>6}{'申购':>8}{'赎回':>8}{'加权':>8}")
    for name, recs in out.items():
        if not recs:
            continue
        n = len([c for c in pd.read_csv(M._env.PROCESSED / SEGMENTS[name][0], nrows=0).columns])
        print(f"{name:<22}{n - 1:>6}"
              f"{np.mean([r['purchase'] for r in recs]):>8.3f}"
              f"{np.mean([r['redeem'] for r in recs]):>8.3f}"
              f"{np.mean([r['weighted'] for r in recs]):>8.3f}")

    (M._env.REPORTS / "segment_compare.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
