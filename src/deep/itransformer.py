"""方向 B：iTransformer（倒置 Transformer）+ 表示探针。

结构：
  1. **多通道面板**：2 个目标（申购/赎回）+ 16 个协变量通道
     （星期几 one-hot、节假日阶段、距月末、国庆前窗口、log 活跃用户数…）。
  2. **实例归一化**：每个窗口、每个通道各自 z-score —— 把"水平漂移"从输入里剥掉。
  3. **直接多步**：一次输出 31 天，不递推、不需要 as-of 冻结。
  4. **对照臂**：同一份输入喂给纯线性投影（DLinear 极简版），用来区分
     "表示有用" 还是 "注意力有用"。

评估：滚动 4 个月（2014-05~08），每月只用该月之前的数据训练，避免单月运气。
最后用全部数据训练一次，输出 9 月预测（submission/deep_predict_table.csv）。

运行：python src/deep/itransformer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for p in (str(SRC), str(SRC / "models"), str(SRC / "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as M  # noqa: I001  —— 注入 .pylibs

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_LEN = 56
PRED_LEN = 31
D_MODEL = 32
LAYERS = 2
HEADS = 4
DROPOUT = 0.25
EPOCHS = 400
PATIENCE = 40
LR = 1e-3
BATCH = 32
SEED = 42


def set_seed() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)


# ---------------------------------------------------------------- 数据
def build_panel() -> tuple[pd.DataFrame, list[str], list[str]]:
    daily = pd.read_csv(M._env.PROCESSED / "daily.csv", parse_dates=["report_date"])
    feat = pd.read_csv(M._env.PROCESSED / "features_window.csv", parse_dates=["report_date"])
    df = feat[["report_date", "weekday", "is_weekend", "holiday_phase",
               "is_guoqing_pre", "dte", "is_month_last5"]].copy()
    df = df.merge(daily[["report_date", "purchase", "redeem", "n_user"]],
                  on="report_date", how="left")
    targets = ["purchase", "redeem"]
    df["log_user"] = np.log1p(df.n_user.ffill())
    df["dte_norm"] = df.dte / 30.0
    for k in range(7):
        df[f"wd_{k}"] = (df.weekday == k).astype(float)
    for ph in ("pre3", "during", "post1", "post2_7"):
        df[f"ph_{ph}"] = (df.holiday_phase == ph).astype(float)
    covariates = (["log_user", "dte_norm", "is_weekend", "is_guoqing_pre", "is_month_last5"]
                  + [f"wd_{k}" for k in range(7)]
                  + [f"ph_{p}" for p in ("pre3", "during", "post1", "post2_7")])
    return df.reset_index(drop=True), targets, covariates


def make_windows(df, targets, covariates, end_dates, seq_len, pred_len,
                 require_y: bool = True):
    cols = targets + covariates
    arr = df[cols].to_numpy(dtype=np.float32)
    idx = {d: i for i, d in enumerate(df.report_date)}
    X, Y, keep = [], [], []
    for d in end_dates:
        i = idx.get(d)
        if i is None or i - seq_len + 1 < 0:
            continue
        if require_y and i + pred_len >= len(df):
            continue
        x = arr[i - seq_len + 1: i + 1].T
        y = arr[i + 1: i + 1 + pred_len, :len(targets)].T
        if np.isnan(x).any():
            continue
        if require_y and np.isnan(y).any():
            continue
        X.append(x)
        Y.append(np.nan_to_num(y))
        keep.append(d)
    return np.stack(X), np.stack(Y), pd.DatetimeIndex(keep)


def instance_norm(X):
    mu = X.mean(axis=2, keepdims=True)
    sd = X.std(axis=2, keepdims=True) + 1e-6
    return (X - mu) / sd, mu, sd


def norm_targets(Y, mu, sd, n=2):
    return (Y - mu[:, :n, :]) / sd[:, :n, :]


def denorm_targets(Yn, mu, sd, n=2):
    return Yn * sd[:, :n, :] + mu[:, :n, :]


# ---------------------------------------------------------------- 模型
class iTransformer(nn.Module):
    def __init__(self, n_ch, seq_len, pred_len, d_model=D_MODEL, heads=HEADS,
                 layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x):
        z = self.encoder(self.embed(x))
        return self.proj(self.norm(z))


class LinearProbe(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.fc = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        return self.fc(x)


def train_model(model, Xtr, Ytr, Xva, Yva, name):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    best, best_state, bad, used = 1e9, None, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b])[:, :2, :], Yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv)[:, :2, :], Yv).item()
        used = epoch + 1
        if v < best - 1e-5:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, used


def mrpe(y_true, y_pred):
    return float(np.mean(np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), 1.0)))


def run_one(df, targets, covariates, train_end, pred_from, verbose=False):
    """用 <= train_end 结束的窗口训练，用 pred_from 结束的窗口预测下 31 天。"""
    dates = df.report_date
    cand = [d for d in dates if d <= train_end]
    cut = cand[int(len(cand) * 0.88)]
    tr_dates = [d for d in cand if d <= cut]
    va_dates = [d for d in cand if d > cut]
    Xtr, Ytr, _ = make_windows(df, targets, covariates, tr_dates, SEQ_LEN, PRED_LEN)
    Xva, Yva, _ = make_windows(df, targets, covariates, va_dates, SEQ_LEN, PRED_LEN)
    Xte, Yte, _ = make_windows(df, targets, covariates, [pred_from], SEQ_LEN, PRED_LEN)
    if len(Xtr) < 60 or len(Xva) < 5 or len(Xte) == 0:
        return None

    Xtr_n, mu_tr, sd_tr = instance_norm(Xtr)
    Xva_n, mu_va, sd_va = instance_norm(Xva)
    Xte_n, mu_te, sd_te = instance_norm(Xte)
    Ytr_n = norm_targets(Ytr, mu_tr, sd_tr)
    Yva_n = norm_targets(Yva, mu_va, sd_va)

    out = {}
    for name, ctor in (("iTransformer", lambda: iTransformer(Xtr.shape[1], SEQ_LEN, PRED_LEN)),
                       ("LinearProbe", lambda: LinearProbe(SEQ_LEN, PRED_LEN))):
        set_seed()
        model, best, used = train_model(ctor(), Xtr_n, Ytr_n, Xva_n, Yva_n, name)
        model.eval()
        with torch.no_grad():
            pred_n = model(torch.from_numpy(Xte_n))[0, :2, :].numpy()
        pred = denorm_targets(pred_n[None], mu_te, sd_te)[0]
        y = Yte[0]
        out[name] = {
            "purchase_mrpe": mrpe(y[0], pred[0]),
            "redeem_mrpe": mrpe(y[1], pred[1]),
            "purchase_bias": float((pred[0] - y[0]).mean() / y[0].mean()),
            "redeem_bias": float((pred[1] - y[1]).mean() / y[1].mean()),
            "inner_l1": float(best), "epochs": int(used),
            "pred": pred, "true": y,
        }
        out[name]["weighted"] = (0.45 * out[name]["purchase_mrpe"]
                                 + 0.55 * out[name]["redeem_mrpe"])
        if verbose:
            print(f"  [{name}] weighted {out[name]['weighted']:.3f} "
                  f"(epoch {used}, inner L1 {best:.3f})")
    out["n_train"] = len(Xtr)
    return out


def predict_final(df, targets, covariates, train_end, pred_from):
    """用 <= train_end 的窗口训练，对 pred_from 之后的 31 天做预测（不需要真实值）。"""
    dates = df.report_date
    cand = [d for d in dates if d <= train_end]
    cut = cand[int(len(cand) * 0.88)]
    tr_dates = [d for d in cand if d <= cut]
    va_dates = [d for d in cand if d > cut]
    Xtr, Ytr, _ = make_windows(df, targets, covariates, tr_dates, SEQ_LEN, PRED_LEN)
    Xva, Yva, _ = make_windows(df, targets, covariates, va_dates, SEQ_LEN, PRED_LEN)
    Xte, _, _ = make_windows(df, targets, covariates, [pred_from], SEQ_LEN, PRED_LEN,
                             require_y=False)

    Xtr_n, mu_tr, sd_tr = instance_norm(Xtr)
    Xva_n, mu_va, sd_va = instance_norm(Xva)
    Xte_n, mu_te, sd_te = instance_norm(Xte)
    Ytr_n = norm_targets(Ytr, mu_tr, sd_tr)
    Yva_n = norm_targets(Yva, mu_va, sd_va)

    set_seed()
    model, best, used = train_model(
        iTransformer(Xtr.shape[1], SEQ_LEN, PRED_LEN), Xtr_n, Ytr_n, Xva_n, Yva_n,
        "iTransformer-final")
    model.eval()
    with torch.no_grad():
        pred_n = model(torch.from_numpy(Xte_n))[0, :2, :].numpy()
    return denorm_targets(pred_n[None], mu_te, sd_te)[0], best, used


def main() -> None:
    df, targets, covariates = build_panel()
    print(f"面板 {len(df)} 天，通道 {2 + len(covariates)}")

    rolling = {}
    for month_start in pd.date_range("2014-05-01", "2014-08-01", freq="MS"):
        month = month_start.strftime("%Y-%m")
        pred_from = month_start - pd.Timedelta(days=1)      # 上一天结束的窗口
        train_end = month_start - pd.Timedelta(days=32)     # 保证 31 天视野不越界
        print(f"\n[{month}] 训练窗口 ≤ {train_end.date()}，预测 {month}")
        r = run_one(df, targets, covariates, train_end, pred_from, verbose=True)
        if r:
            entry = {"n_train": r["n_train"],
                     "true": r["iTransformer"]["true"].tolist()}
            for k in ("iTransformer", "LinearProbe"):
                if k in r:
                    entry[k] = {kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                                for kk, vv in r[k].items()}
            rolling[month] = entry

    print("\n" + "=" * 78)
    print("滚动验证（各月 31 天）")
    print("=" * 78)
    print(f"{'月份':<9}{'模型':<16}{'申购':>8}{'赎回':>8}{'加权':>8}{'申购偏差':>10}{'赎回偏差':>10}")
    for m, r in rolling.items():
        for name in ("iTransformer", "LinearProbe"):
            if name in r:
                x = r[name]
                print(f"{m:<9}{name:<16}{x['purchase_mrpe']:>8.3f}{x['redeem_mrpe']:>8.3f}"
                      f"{x['weighted']:>8.3f}{x['purchase_bias']:>10.1%}{x['redeem_bias']:>10.1%}")

    keys = [m for m in rolling if "iTransformer" in rolling[m]]
    for name in ("iTransformer", "LinearProbe"):
        avg = np.mean([rolling[m][name]["weighted"] for m in keys])
        avg_p = np.mean([rolling[m][name]["purchase_mrpe"] for m in keys])
        avg_r = np.mean([rolling[m][name]["redeem_mrpe"] for m in keys])
        print(f"  {name} 四个月平均：申购 {avg_p:.3f} 赎回 {avg_r:.3f} 加权 {avg:.3f}")

    out = {"rolling": rolling, "config": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN,
                                          "d_model": D_MODEL, "layers": LAYERS,
                                          "dropout": DROPOUT}}
    (_p := M._env.REPORTS / "deep_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写出 {_p}")


if __name__ == "__main__":
    main()
