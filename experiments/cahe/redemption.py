"""申赎历史的趋势分解、树回归和直接多步预测。由赛题历史从头拟合。"""

import numpy as np
import pandas as pd
import torch
from torch import nn
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from inputs import calendar_features, WEEKEND_CLOSURES, CLOSURES, MAKEUP_DAYS, TARGETS


def period_curve(series, idx):
    wd = series.index.weekday
    q = series.groupby(wd).quantile([0.05, 0.95]).unstack()
    low, high = q.reindex(wd).to_numpy().T
    x = series.clip(lower=low, upper=high)
    weeks = series.index.year * 100 + series.index.isocalendar().week.to_numpy(dtype=int)
    relative = x / x.groupby(weeks).transform("mean").clip(lower=1)
    weekday = relative.groupby(wd).median()
    weekday = weekday / weekday.mean()
    exposures = pd.Series(weekday.reindex(wd).values, index=x.index).groupby(x.index.day).mean()
    calendar_day = x.groupby(x.index.day).median() / exposures
    return (
        weekday.reindex(idx.weekday).values
        * calendar_day.reindex(idx.day, fill_value=calendar_day.median()).values
    ), weekday


def _trees(series, future):
    train, factors = period_curve(series, series.index)
    projected, _ = period_curve(series, future)
    prev = calendar_features(series.index, through_september=True).to_numpy(dtype=float)
    out = calendar_features(future, through_september=True).to_numpy(dtype=float)
    recent = series.shift(30).rolling(28, min_periods=7).mean() / series.mean()

    def features(dt, seasonal, cal, history):
        return np.column_stack([cal, np.log(seasonal), factors.reindex(dt.weekday).values, history])

    x = features(series.index, train, prev, recent.fillna(1).values)
    future_x = features(
        future, projected, out, np.full(len(future), series.tail(28).mean() / series.mean())
    )
    cat = CatBoostRegressor(
        iterations=150,
        depth=3,
        loss_function="MAE",
        l2_leaf_reg=5,
        learning_rate=0.04,
        random_seed=42,
        allow_writing_files=False,
        thread_count=2,
        verbose=False,
    )
    cat.fit(x, np.log(series.to_numpy() / train))
    a = projected * np.exp(np.clip(cat.predict(future_x), -0.4, 0.4))
    light = LGBMRegressor(
        n_estimators=80,
        num_leaves=7,
        min_child_samples=8,
        max_depth=3,
        objective="mae",
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
    )
    light.fit(prev, series)
    b = light.booster_.predict(out, num_threads=2)
    return a, b, train, projected


class CenteredLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = nn.Linear(28, 30)

    def forward(self, x):
        src = x.transpose(1, 2)
        origin = src[:, :, -1:]
        return (self.mapping(src - origin) + origin).transpose(1, 2)


class SharedContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(28, 32)
        self.summary = nn.Linear(32, 16)
        self.mix = nn.Linear(48, 32)
        self.drop = nn.Dropout(0.2)
        self.output = nn.Linear(32, 30)

    def forward(self, x):
        center = x.mean(dim=1, keepdim=True)
        scale = x.std(dim=1, keepdim=True) + 1.0e-5
        tokens = self.input_layer(((x - center) / scale).transpose(1, 2))
        global_info = nn.functional.gelu(self.summary(tokens)).mean(1, keepdim=True)
        inputs = torch.cat((tokens, global_info.expand(-1, x.shape[-1], -1)), dim=2)
        skip = self.drop(nn.functional.gelu(self.mix(inputs)))
        return self.output(tokens + skip).transpose(1, 2) * scale + center


def _extrapolate(arr, kind, seed):
    torch.manual_seed(seed)
    windows = torch.tensor(arr, dtype=torch.float32).unfold(0, 58, 1).transpose(1, 2)
    source = windows[:, :28].contiguous()
    target = windows[:, 28:].contiguous()
    if kind == "linear":
        net, lr, steps, wd = CenteredLinear(), 0.01, 150, 0.01
    else:
        net, lr, steps, wd = SharedContext(), 0.005, 120, 0.02
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = nn.functional.l1_loss(net(source), target)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    net.eval()
    with torch.no_grad():
        data = torch.tensor(arr[-28:], dtype=torch.float32)[None]
        return net(data)[0, :, 1].numpy()


def predict(history, date, seed=42):
    future = pd.date_range(date, periods=30)
    h = history.loc[history.index < date, TARGETS].astype(float)
    train = h.loc["2014-03-01":, "redeem"]
    cat, light, prev, periodic = _trees(train, future)
    levels = h.loc["2014-01-01":]
    linear = np.exp(_extrapolate(np.log(levels.values), "linear", seed))
    seas = np.column_stack(
        [period_curve(h.loc["2014-03-01":, key], levels.index)[0] for key in TARGETS]
    )
    calendar = calendar_features(levels.index, through_september=True)
    flags = calendar[["work", "holiday", "week_sin", "week_cos"]].to_numpy(dtype=float)
    residual = np.column_stack([np.log(levels.values / seas), flags])
    context = periodic * np.exp(_extrapolate(residual, "shared", seed).clip(-0.4, 0.4))
    raw = np.mean([cat, light, linear, context], axis=0)
    fit_ratio = pd.Series(train.to_numpy() / prev, index=train.index)
    similar = [pd.DatetimeIndex(group) for group in zip(*WEEKEND_CLOSURES)]
    similar.append(MAKEUP_DAYS[(MAKEUP_DAYS.year == 2014) & (MAKEUP_DAYS.weekday == 6)])
    for peers in similar:
        available = fit_ratio.reindex(peers).dropna()
        use = future.isin(peers)
        if len(available) and use.any():
            raw[use] = 0.45 * raw[use] + 0.55 * periodic[use] * available.median()
    adjusted = np.rint(raw.clip(1))
    qualifying = train.index.isin(CLOSURES) & (train.index >= pd.Timestamp("2014-04-01"))
    normal = (train / train.shift(1).rolling(28).mean())[qualifying].median()
    weekday_break = future.isin(CLOSURES) & (future.weekday < 5)
    if np.isfinite(normal):
        adjusted[weekday_break] = (
            0.25 * adjusted[weekday_break] + 0.75 * normal * train.iloc[-28:].mean()
        )
    return pd.Series(adjusted, index=future, name="redeem")
