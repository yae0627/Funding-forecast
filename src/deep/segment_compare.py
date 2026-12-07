"""在每月首日预测未来 30 天，对全平台真值计分。

S10 / SC 在每个起点仅用此前的申购份额选分群。另复核原提交所用固定 SC 分群，
并比较三个随机种子的逐日预测均值。原阶段 7 的历史记录保存在 segment_compare.json。
运行：python src/deep/segment_compare.py
输出：reports/segment_backtest.json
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
    "S6": ("segment_daily.csv", None),
    "S10": ("segment10_all.csv", 0.2),
    "SC": ("segment_city_all.csv", 0.5),
    "SC_published_cells": ("segment_city_daily.csv", None),
}


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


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


def forecasts(total, seg, allowed, threshold, seed):
    all_purchase = seg.filter(regex="^p_")
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        p_cols = all_purchase.columns
        if threshold is not None:
            sums = all_purchase.loc[all_purchase.index < month_start].sum()
            p_cols = sums[(100 * sums / sums.sum()).round(2) >= threshold].index
        targets = list(p_cols) + ["r_" + c[2:] for c in p_cols]
        n_p = len(p_cols)
        df = total[CAL].join(seg[targets]).loc[:month_start - pd.Timedelta(days=1)]
        numeric = np.array([c not in CAL for c in targets + CAL])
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
        Xte = df[targets + CAL].iloc[-SEQ_LEN:].to_numpy(np.float32).T[None]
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

        set_seed(seed)
        model = train(iTransformer(len(targets) + len(CAL)),
                      inorm(Xtr), (Ytr - mu_tr) / sd_tr,
                      inorm(Xva), (Yva - mu_va) / sd_va, n_t)
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(inorm(Xte)))[0, :n_t, :].numpy()
        pred = np.clip(out * sd_te[0] + mu_te[0], 0, None)

        values = np.column_stack([pred[:n_p, :30].sum(0), pred[n_p:, :30].sum(0)])
        yield pd.DataFrame(values, index=pd.date_range(month_start, periods=30),
                           columns=["purchase", "redeem"])


def evaluate(total, pred):
    records = []
    for month, rows in pred.groupby(pred.index.to_period("M")):
        if len(rows) != 30:
            raise ValueError(f"{month} 缺少预测日期")
        actual = total.loc[rows.index]
        values = M.platform_metrics(actual, rows)
        records.append({"month": str(month), **values})
    return records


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
    torch.set_num_threads(1)
    allowed = allowed_dates(total)
    out = {}
    for name, (fname, threshold) in SEGMENTS.items():
        seg = pd.read_csv(M._env.PROCESSED / fname, index_col=0, parse_dates=True)
        seeds = (42, 7, 123) if name.startswith("SC") else (42,)
        predictions = []
        for seed in seeds:
            pred = pd.concat(forecasts(total, seg, allowed, threshold, seed))
            predictions.append(pred)
            out[f"{name}_seed_{seed}"] = evaluate(total, pred)
        if len(seeds) > 1:
            out[f"{name}_ensemble"] = evaluate(total, sum(predictions) / len(seeds))

    for name, records in out.items():
        print(f"{name}: {np.mean([r['weighted'] for r in records]):.4f}")
    result = {"horizon_days": 30, "target": "full platform", "records": out}
    (M._env.REPORTS / "segment_backtest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
