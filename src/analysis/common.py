"""阶段 1（数据分析）公用工具。

职责：
  - 把 src/ 加入 sys.path，复用 _env 的路径与字体设置
  - 提供日级表的加载（带缓存 data/processed/daily.csv）
  - 统一的出图保存函数

只被 src/analysis/ 下的脚本使用。
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import _env  # noqa: E402

import pandas as pd  # noqa: E402

_env.use_cjk_font()

FMT = "%Y%m%d"
CACHE = _env.PROCESSED / "daily.csv"


def load_daily(force: bool = False) -> pd.DataFrame:
    """日级申赎表（427 行）。首次运行从原始表聚合，之后读缓存。"""
    if CACHE.exists() and not force:
        df = pd.read_csv(CACHE, parse_dates=["report_date"])
    else:
        b = pd.read_csv(_env.DATA_RAW / "user_balance_table.csv")
        b["report_date"] = pd.to_datetime(b.report_date.astype(str), format=FMT)
        g = b.groupby("report_date")
        df = pd.DataFrame({
            "purchase": g.total_purchase_amt.sum(),
            "redeem": g.total_redeem_amt.sum(),
            "share": g.share_amt.sum(),
            "consume": g.consume_amt.sum(),
            "transfer": g.transfer_amt.sum(),
            "n_user": g.user_id.nunique(),
        }).reset_index()
        cal = pd.DataFrame(
            {"report_date": pd.date_range(df.report_date.min(), df.report_date.max())})
        df = cal.merge(df, on="report_date", how="left")
        df[["purchase", "redeem", "share", "consume", "transfer"]] = \
            df[["purchase", "redeem", "share", "consume", "transfer"]].fillna(0)
        df["n_user"] = df.n_user.fillna(0).astype(int)
        df.to_csv(CACHE, index=False, encoding="utf-8")

    df["weekday"] = df.report_date.dt.dayofweek
    df["is_weekend"] = (df.weekday >= 5).astype(int)
    df["ym"] = df.report_date.dt.to_period("M")
    return df


def save(fig, name: str) -> Path:
    """保存到 reports/figures/，返回路径。"""
    path = _env.FIGS / name
    fig.savefig(path, dpi=130)
    return path
