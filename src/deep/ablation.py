"""消融实验：新的"形状通道"到底有没有用？

三组输入（同一模型、同一切分、同一超参）：
  A 全部 17 通道
  B 去掉 5 个形状通道（p_rel28 / r_rel28 / p_wd_rel / r_wd_rel / net_ratio）→ 12 通道
  C 只留 目标 + 日历（2 + 7 = 9 通道），去掉形状、规模、市场

评估：2014-05 ~ 2014-08 四个月滚动窗口（训练窗口结束日 ≤ 月初 − 32 天）。

运行：python src/deep/ablation.py
输出：reports/ablation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M  # noqa: I001  —— 注入 .pylibs

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PANEL = M._env.PROCESSED / "deep_panel.csv"
SEQ_LEN, PRED_LEN = 56, 31
D_MODEL, LAYERS, HEADS, DROPOUT = 32, 2, 4, 0.25
EPOCHS, PATIENCE, LR, BATCH, SEED = 300, 30, 1e-3, 32, 42

TARGETS = ["purchase", "redeem"]
SHAPE = ["p_rel28", "r_rel28", "p_wd_rel", "r_wd_rel", "net_ratio"]
SCALE = ["log_user"]
CAL = ["wd_sin", "wd_cos", "is_weekend", "dte_norm", "ph_pre3", "ph_during", "ph_post"]
MARKET = ["term_spread", "yield_chg30"]

CONFIGS = {
    "A 全部(17)": TARGETS + SHAPE + SCALE + CAL + MARKET,
    "B 去形状(12)": TARGETS + SCALE + CAL + MARKET,
    "C 仅目标+日历(9)": TARGETS + CAL,
}
NUMERIC = set(TARGETS + SHAPE + SCALE + MARKET)


def set_seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    df.index.name = "report_date"
    return df


def make_windows(arr, dates, end_dates, seq_len, pred_len):
    idx = {d: i for i, d in enumerate(dates)}
    X, Y, keep = [], [], []
    for d in end_dates:
        i = idx.get(d)
        if i is None or i - seq_len + 1 < 0 or i + pred_len >= len(dates):
            continue
        x = arr[i - seq_len + 1:i + 1].T
        y = arr[i + 1:i + 1 + pred_len, :2].T
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        X.append(x)
        Y.append(y)
        keep.append(d)
    return np.stack(X), np.stack(Y), keep


def normalize(X, numeric_mask):
    """只对数值通道做实例归一化；日历通道保持原值。"""
    Xn = X.copy()
    mu = X[:, numeric_mask, :].mean(axis=2, keepdims=True)
    sd = X[:, numeric_mask, :].std(axis=2, keepdims=True) + 1e-6
    Xn[:, numeric_mask, :] = (X[:, numeric_mask, :] - mu) / sd
    return Xn, mu, sd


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


def train(model, Xtr, Ytr, Xva, Yva):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    best, state, bad = 1e9, None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xt[b])[:, :2, :], Yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv)[:, :2, :], Yv).item()
        if v < best - 1e-5:
            best, state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, best


def mrpe(y, p):
    return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1.0)))


def valid_end_dates(df):
    """所有通道都无 NaN 的窗口结束日（用于让三个配置训练/评估同一批窗口）。"""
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


def run_config(df, cols, allowed):
    arr = df[cols].to_numpy(dtype=np.float32)
    numeric_mask = np.array([c in NUMERIC for c in cols])
    # 目标在列中的位置
    t_idx = [cols.index(t) for t in TARGETS]

    records = []
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        train_end = month_start - pd.Timedelta(days=32)
        pred_from = month_start - pd.Timedelta(days=1)
        cand = [d for d in df.index if d <= train_end and d in allowed]
        cut = cand[int(len(cand) * 0.88)]
        Xtr, Ytr, _ = make_windows(arr, df.index, [d for d in cand if d <= cut],
                                   SEQ_LEN, PRED_LEN)
        Xva, Yva, _ = make_windows(arr, df.index, [d for d in cand if d > cut],
                                   SEQ_LEN, PRED_LEN)
        Xte, Yte, _ = make_windows(arr, df.index, [pred_from], SEQ_LEN, PRED_LEN)
        if len(Xtr) < 60 or len(Xte) == 0:
            continue

        # 用输入窗口的目标通道统计量做目标归一化（不用未来）
        mu_t = Xtr[:, t_idx, :].mean(axis=2, keepdims=True)
        sd_t = Xtr[:, t_idx, :].std(axis=2, keepdims=True) + 1e-6
        Xtr_n, _, _ = normalize(Xtr, numeric_mask)
        Xva_n, _, _ = normalize(Xva, numeric_mask)
        Xte_n, mu_te, sd_te = normalize(Xte, numeric_mask)
        mu_te_t = Xte[:, t_idx, :].mean(axis=2, keepdims=True)
        sd_te_t = Xte[:, t_idx, :].std(axis=2, keepdims=True) + 1e-6

        Ytr_n = (Ytr - mu_t) / sd_t
        Yva_n = (Yva - (Xva[:, t_idx, :].mean(axis=2, keepdims=True))) / \
                (Xva[:, t_idx, :].std(axis=2, keepdims=True) + 1e-6)

        set_seed()
        model, best = train(iTransformer(len(cols)), Xtr_n, Ytr_n, Xva_n, Yva_n)
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(Xte_n))[0, :2, :].numpy()
        pred = out * sd_te_t[0] + mu_te_t[0]
        y = Yte[0]
        records.append({
            "month": month_start.strftime("%Y-%m"),
            "purchase": mrpe(y[0], pred[0]), "redeem": mrpe(y[1], pred[1]),
            "weighted": 0.45 * mrpe(y[0], pred[0]) + 0.55 * mrpe(y[1], pred[1]),
            "purchase_bias": float((pred[0] - y[0]).mean() / y[0].mean()),
            "redeem_bias": float((pred[1] - y[1]).mean() / y[1].mean()),
            "n_train": int(len(Xtr)),
        })
    return records


def main():
    df = load_panel()
    print(f"面板 {df.shape[0]} 天 × {df.shape[1]} 通道")
    allowed = valid_end_dates(df)
    print(f"三个配置共用的窗口结束日：{len(allowed)} 个（保证训练/评估样本一致）")
    out = {}
    for name, cols in CONFIGS.items():
        print(f"\n[{name}] 通道 {len(cols)}")
        recs = run_config(df, cols, allowed)
        out[name] = recs
        for r in recs:
            print(f"  {r['month']}  申购 {r['purchase']:.3f} 赎回 {r['redeem']:.3f} "
                  f"加权 {r['weighted']:.3f}（训练窗口 {r['n_train']}）")
        if recs:
            avg = np.mean([r["weighted"] for r in recs])
            print(f"  平均加权 {avg:.3f}")

    print("\n" + "=" * 78)
    print("消融汇总（四个月平均）")
    print("=" * 78)
    print(f"{'配置':<18}{'通道数':>6}{'申购':>8}{'赎回':>8}{'加权':>8}")
    for name, cols in CONFIGS.items():
        recs = out[name]
        if not recs:
            continue
        print(f"{name:<18}{len(cols):>6}"
              f"{np.mean([r['purchase'] for r in recs]):>8.3f}"
              f"{np.mean([r['redeem'] for r in recs]):>8.3f}"
              f"{np.mean([r['weighted'] for r in recs]):>8.3f}")

    (M._env.REPORTS / "ablation.json").write_text(
        json.dumps({"configs": {k: v for k, v in out.items()}}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n已写出 reports/ablation.json")


if __name__ == "__main__":
    main()
