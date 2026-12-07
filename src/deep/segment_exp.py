"""实验：把 2 条总量序列拆成 12 条分群序列，iTransformer 会不会更好？

A 总量目标（2 条）：purchase / redeem + 7 个日历通道
B 分群目标（12 条）：6 个余额档的申购 + 6 个余额档的赎回 + 7 个日历通道
   —— 分群预测后**加总回总量**再评估（分档合计恒等于总量，已校验误差 0）。

评估：2014-05 ~ 2014-08 四个月滚动，共用同一批窗口（311 个可用结束日）。

运行：python src/deep/segment_exp.py
输出：reports/segment_exp.json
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


def set_seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def load() -> tuple[pd.DataFrame, list[str], list[str]]:
    total = pd.read_csv(M._env.PROCESSED / "deep_panel.csv", index_col=0, parse_dates=True)
    seg = pd.read_csv(M._env.PROCESSED / "segment_daily.csv", index_col=0, parse_dates=True)
    df = total[CAL + ["purchase", "redeem"]].join(seg, how="left")
    p_cols = [c for c in seg.columns if c.startswith("p_")]
    r_cols = [c for c in seg.columns if c.startswith("r_")]
    return df, p_cols, r_cols


class iTransformer(nn.Module):
    def __init__(self, n_ch, n_out):
        super().__init__()
        self.embed = nn.Linear(SEQ_LEN, D_MODEL)
        layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, D_MODEL * 2,
                                           DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(D_MODEL)
        self.proj = nn.Linear(D_MODEL, PRED_LEN)
        self.n_out = n_out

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


def build_arrays(df, targets, allowed, ends):
    """返回 X[B,C,L]、Y[B,n_targets,S]。"""
    cols = list(targets) + CAL
    arr = df[cols].to_numpy(np.float32)
    idx = {d: i for i, d in enumerate(df.index)}
    X, Y = [], []
    for d in ends:
        if d not in allowed:
            continue
        i = idx[d]
        X.append(arr[i - SEQ_LEN + 1:i + 1].T)
        Y.append(arr[i + 1:i + 1 + PRED_LEN, :len(targets)].T)
    return np.stack(X), np.stack(Y)


def mrpe(y, p):
    return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1.0)))


def run(df, targets, allowed, agg):
    n_t = len(targets)
    cols = list(targets) + CAL
    numeric = np.array([c not in CAL for c in cols])
    t_idx = list(range(n_t))

    recs = []
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        train_end = month_start - pd.Timedelta(days=32)
        pred_from = month_start - pd.Timedelta(days=1)
        cand = [d for d in df.index if d <= train_end]
        cut = cand[int(len(cand) * 0.88)]
        Xtr, Ytr = build_arrays(df, targets, allowed, [d for d in cand if d <= cut])
        Xva, Yva = build_arrays(df, targets, allowed, [d for d in cand if d > cut])
        Xte, Yte = build_arrays(df, targets, allowed, [pred_from])
        if len(Xtr) < 60 or len(Xte) == 0:
            continue

        def instance_norm(X):
            Xn = X.copy()
            mu = X[:, numeric, :].mean(axis=2, keepdims=True)
            sd = X[:, numeric, :].std(axis=2, keepdims=True) + 1e-6
            Xn[:, numeric, :] = (X[:, numeric, :] - mu) / sd
            return Xn

        Xtr_n = instance_norm(Xtr)
        Xva_n = instance_norm(Xva)
        Xte_n = instance_norm(Xte)
        mu_te_y = Xte[:, :n_t, :].mean(axis=2, keepdims=True)
        sd_te_y = Xte[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6

        # 目标按"输入窗口对应通道"的统计量归一化
        mu_y = Xtr[:, :n_t, :].mean(axis=2, keepdims=True)
        sd_y = Xtr[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6
        Ytr_n = (Ytr - mu_y) / sd_y
        mu_vy = Xva[:, :n_t, :].mean(axis=2, keepdims=True)
        sd_vy = Xva[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6
        Yva_n = (Yva - mu_vy) / sd_vy
        mu_te_y = Xte[:, :n_t, :].mean(axis=2, keepdims=True)
        sd_te_y = Xte[:, :n_t, :].std(axis=2, keepdims=True) + 1e-6

        set_seed()
        model = train(iTransformer(len(cols), n_t), Xtr_n, Ytr_n, Xva_n, Yva_n, n_t)
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(Xte_n))[0, :n_t, :].numpy()
        pred = np.clip(out * sd_te_y[0] + mu_te_y[0], 0, None)

        if agg == "sum_segments":
            # 前 6 列是申购各档，后 6 列是赎回各档
            pred_t = np.vstack([pred[:6].sum(0), pred[6:].sum(0)])
            true_t = np.vstack([Yte[0][:6].sum(0), Yte[0][6:].sum(0)])
        else:
            pred_t, true_t = pred, Yte[0]

        recs.append({
            "month": month_start.strftime("%Y-%m"),
            "purchase": mrpe(true_t[0], pred_t[0]),
            "redeem": mrpe(true_t[1], pred_t[1]),
            "weighted": 0.45 * mrpe(true_t[0], pred_t[0]) + 0.55 * mrpe(true_t[1], pred_t[1]),
        })
    return recs


def valid_ends(df):
    arr = df.to_numpy(float)
    idx = {d: i for i, d in enumerate(df.index)}
    ok = set()
    for d in df.index:
        i = idx[d]
        if i - SEQ_LEN + 1 < 0 or i + PRED_LEN >= len(df):
            continue
        if np.isnan(arr[i - SEQ_LEN + 1:i + PRED_LEN + 1]).any():
            continue
        ok.add(d)
    return ok


def main():
    df, p_cols, r_cols = load()
    allowed = valid_ends(df[["purchase", "redeem"] + CAL])
    print(f"可用窗口 {len(allowed)} 个；分群列 {len(p_cols)}+{len(r_cols)}")

    configs = {
        "A 总量(2 目标)": (["purchase", "redeem"], "direct"),
        "B 分群(12 目标→加总)": (p_cols + r_cols, "sum_segments"),
    }
    out = {}
    for name, (targets, agg) in configs.items():
        print(f"\n[{name}]")
        recs = run(df, targets, allowed, agg)
        out[name] = recs
        for r in recs:
            print(f"  {r['month']}  申购 {r['purchase']:.3f} 赎回 {r['redeem']:.3f} "
                  f"加权 {r['weighted']:.3f}")
        if recs:
            print(f"  平均加权 {np.mean([r['weighted'] for r in recs]):.3f}")

    print("\n" + "=" * 70)
    for name, recs in out.items():
        if recs:
            print(f"{name:<24} 平均加权 {np.mean([r['weighted'] for r in recs]):.3f}")

    (M._env.REPORTS / "segment_exp.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
