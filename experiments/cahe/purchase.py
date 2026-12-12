"""Re-estimate calendar LR plus variable-attention and dense residual forecasters on CPU.

Architecture references:
https://arxiv.org/abs/2310.06625 and the model description linked in inputs.py.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from inputs import TARGETS, DAY, calendar_features, design, purchase_level

SEEDS = (42, 1024, 2024, 77, 314)
OUT = 30
WIDTH = 16


class TokenModel(nn.Module):
    """Joint attention over history channels and known future calendar series."""

    def __init__(self):
        super().__init__()
        self.history = nn.Linear(28, WIDTH)
        self.calendar = nn.Linear(OUT, WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, num_heads=2, dropout=0.15, batch_first=True)
        self.normalize = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(3)])
        self.dropout = nn.Dropout(0.15)
        self.hidden = nn.Linear(WIDTH, WIDTH * 2)
        self.return_layer = nn.Linear(WIDTH * 2, WIDTH)
        self.output = nn.Linear(WIDTH, OUT)

    def forward(self, x, c):
        indices = [0, *range(2, x.size(2))]
        past = self.history(x[:, -28:, indices].transpose(1, 2))
        future = self.calendar(c.transpose(1, 2))
        data = self.dropout(torch.cat((past, future), dim=1))
        query = self.attention(data, data, data, need_weights=False)[0]
        state = self.normalize[0](data + self.dropout(query))
        detail = self.dropout(nn.functional.gelu(self.hidden(state)))
        final = self.normalize[1](state + self.dropout(self.return_layer(detail)))
        return self.output(self.normalize[2](final)[:, 0]).unsqueeze(-1)


class ContextModel(nn.Module):
    """Forecast each day from the same recent-history embedding and its own calendar row."""

    def __init__(self, n_features, n_events):
        super().__init__()
        self.reduce = nn.Linear(56 * n_features, WIDTH)
        self.compress = nn.Linear(WIDTH, WIDTH)
        self.drop = nn.Dropout(0.15)
        self.join = nn.Linear(WIDTH + n_events, WIDTH)
        self.output = nn.Linear(WIDTH, 2)

    def forward(self, x, c):
        summary = nn.functional.gelu(self.reduce(x.flatten(1)))
        encoded = self.compress(self.drop(summary)).unsqueeze(1)
        aug = torch.cat([encoded.expand(-1, c.size(1), -1), c], 2)
        return self.output(nn.functional.gelu(self.join(aug)))


def batches(history):
    # Every out-of-sample training target is already fully observed at the issue date.
    issues = pd.date_range("2014-01-01", history.index[-1] - 29 * DAY)
    x, c, y = [], [], []
    for origin in issues:
        dates = pd.date_range(origin, periods=OUT)
        a, b, last = design(history, dates)
        z = history.loc[dates, TARGETS].to_numpy()
        if (z > 0).all() and (last > 0).all():
            x.append(a)
            c.append(b)
            y.append(np.log(z / last))
    return tuple(torch.from_numpy(np.stack(v).astype(np.float32)) for v in (x, c, y))


def trained_forecast(algorithm, seed, samples, current):
    x, c, y = samples
    rows = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    if algorithm == "tokens":
        net = TokenModel()
        y = y[:, :, :1]
    else:
        net = ContextModel(x.size(-1), c.size(-1))
    solver = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    cooling = optim.lr_scheduler.CosineAnnealingLR(solver, T_max=800, eta_min=0.00005)
    for _ in range(80):
        b = torch.randint(len(y), (32,), generator=rows)
        solver.zero_grad(set_to_none=True)
        prediction = net(x[b], c[b])
        loss = nn.functional.huber_loss(prediction, y[b], delta=0.25)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        solver.step()
        cooling.step()
    net.eval()
    with torch.inference_mode():
        hist, fut, base = current
        multiplier = net(hist[None], fut[None])[0, :, 0].clip(-1.0, 1.0).exp()
        # 先保留 float32 最短十进制表示，再按双精度做种子平均。
        return (base[:, 0] * multiplier).numpy().astype(str).astype(float)


def predict(ledger, issue):
    history = ledger.loc[ledger.index < issue]
    dates = pd.date_range(issue, periods=OUT)
    data = batches(history)
    current = tuple(torch.tensor(a, dtype=torch.float32) for a in design(history, dates))
    level = purchase_level(history, dates)
    flags = calendar_features(dates)
    protected = flags.holiday | flags.makeup | (flags.lead <= 3) | (flags.lag <= 3)
    ensemble = []
    for kind in ["tokens", "context"]:
        members = [trained_forecast(kind, seed, data, current) for seed in SEEDS]
        ensemble.append(np.mean(members, axis=0))
    result = np.where(protected, level, 0.9 * level + 0.1 * np.mean(ensemble, axis=0))
    return pd.Series(result, index=dates, name="purchase")
