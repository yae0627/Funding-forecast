"""阶段 3 公用：读特征表、切分、指标。

指标沿用官方口径的离线代理：
    每日相对误差 = |预测 - 真实| / 真实
    加权误差 = 0.45 × 申购平均相对误差 + 0.55 × 赎回平均相对误差
另外记录中位数、90 分位、以及"误差>0.3 的天数占比"（官方评分里超过 0.3 当天得 0 分）。
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import _env  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ID_COLS = ["report_date", "split", "asof_date", "purchase", "redeem"]
CAT_COLS = ["weekday", "holiday_type", "holiday_phase"]
TARGET_WEIGHTS = (0.45, 0.55)


def load_features(mode: str = "window") -> pd.DataFrame:
    df = pd.read_csv(_env.PROCESSED / f"features_{mode}.csv",
                     parse_dates=["report_date", "asof_date"])
    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    return df


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS]


def split_xy(df: pd.DataFrame, target: str):
    """返回 (train_df, valid_df, 特征列)。"""
    feats = feature_cols(df)
    tr = df[df.split == "train"].copy()
    va = df[df.split == "valid"].copy()
    return tr, va, feats


def rel_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), 1.0)


def report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    e = rel_error(y_true, y_pred)
    out = {
        "name": name,
        "mrpe": float(e.mean()),
        "median": float(np.median(e)),
        "p90": float(np.quantile(e, 0.9)),
        "share_over_0.3": float((e > 0.3).mean()),
        "mae_wan": float(np.abs(y_pred - y_true).mean() / 1e6),
    }
    return out


def platform_metrics(actual: pd.DataFrame, predicted: pd.DataFrame) -> dict:
    """对齐日期后，在全平台申购和赎回总额上评分。"""
    if not actual.index.equals(predicted.index):
        raise ValueError("预测与全平台真值的日期不一致")
    targets = ["purchase", "redeem"]
    error = rel_error(actual[targets].to_numpy(), predicted[targets].to_numpy())
    if not np.isfinite(error).all():
        raise ValueError("回测误差含有非有限值")
    means = error.mean(axis=0)
    return {"purchase": float(means[0]), "redeem": float(means[1]),
            "weighted": float(means @ TARGET_WEIGHTS),
            "weighted_over_30pct": float((error > 0.30).mean(axis=0) @ TARGET_WEIGHTS)}
