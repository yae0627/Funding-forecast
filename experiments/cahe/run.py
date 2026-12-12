"""用赛题原始数据从头训练，输出到当前实验目录。"""

from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from inputs import HERE, ISSUE, read_ledger, TARGETS
import purchase
import redemption
from submission.make_submission import submission_table


def forecast(daily, issue=ISSUE):
    cutoff = pd.Timestamp(issue)
    history = daily.loc[daily.index < cutoff].copy()
    if cutoff.day != 1 or cutoff < pd.Timestamp("2014-06-01") or cutoff > ISSUE:
        raise ValueError("实验支持 2014 年 6 至 9 月的月初起报")
    if not history.index.equals(pd.date_range("2013-07-01", cutoff - pd.Timedelta(days=1))):
        raise ValueError("预测截止日前的日期必须连续且唯一")
    if not np.isfinite(history.to_numpy()).all() or (history[TARGETS] <= 0).any().any():
        raise ValueError("输入金额或利率不完整")
    inflow = purchase.predict(history, cutoff)
    outflow = redemption.predict(history, cutoff)
    result = pd.concat([inflow, outflow], axis=1)
    if not result.index.equals(pd.date_range(cutoff, periods=30)):
        raise ValueError("预测日期不连续")
    return result


def submission_bytes(result):
    if not result.index.equals(pd.date_range(ISSUE, periods=30)):
        raise ValueError("日期必须完整覆盖九月")
    if not np.isfinite(result.to_numpy()).all() or (result <= 0).any().any():
        raise ValueError("预测金额必须为有限正数")
    table = submission_table(result)
    return table.to_csv(index=False, header=False, lineterminator="\r\n").encode("ascii")


def main():
    torch.set_num_threads(2)
    daily = read_ledger(ISSUE)
    september = forecast(daily)
    payload = submission_bytes(september)
    checks = {
        "as_of": str(daily.index.max().date()),
        "rows": len(payload.splitlines()),
        "sha256_crlf": hashlib.sha256(payload).hexdigest(),
        "sha256_lf": hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest(),
        "online_score": None,
        "mean_wan": (september.mean() / 1e6).to_dict(),
        "reference_method": "https://github.com/wonder37-debug/fund-flow-forecast/tree/5d8150a5db413a9e5b06e03cbe3b2fcd5e3dedbe",
    }
    if checks["rows"] != 30 or any(
        len(line.split(b",")) != 3 or not all(q.isdigit() for q in line.split(b","))
        for line in payload.splitlines()
    ):
        raise ValueError("提交格式校验未通过")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)
        result = folder / "tc_comp_predict_table.csv"
        audit = folder / "run_check.json"
        result.write_bytes(payload)
        audit.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        audit.replace(HERE / audit.name)
        result.replace(HERE / result.name)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
