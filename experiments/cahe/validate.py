"""逐月从起报日前的流水重训，复核时间隔离并验证九月实验文件。"""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from inputs import HERE, ISSUE, read_ledger, TARGETS
from run import forecast, submission_bytes
from models.flow_dynamics import forecast as scored_forecast


def backtest(raw, issue):
    # 在按账户计算首次出现日期前截断数据，再与整段聚合的历史前缀对照。
    past = read_ledger(issue)
    pd.testing.assert_frame_equal(past, raw.loc[raw.index < issue])
    prediction = forecast(past, issue)
    if issue.month == 8:
        perturbed = raw.copy()
        perturbed.loc[issue:] = np.nan
        pd.testing.assert_frame_equal(prediction, forecast(perturbed, issue), check_exact=True)

    actual = raw.loc[prediction.index, TARGETS]
    benchmark = scored_forecast(past, issue)
    error = np.abs(prediction.round() / actual - 1).mean().to_numpy()
    reference_error = np.abs(benchmark.round() / actual - 1).mean().to_numpy()
    return {
        "last_training_day": str(past.index[-1].date()),
        "first_target": str(prediction.index[0].date()),
        "last_target": str(prediction.index[-1].date()),
        "mape_purchase": float(error[0]),
        "mape_redeem": float(error[1]),
        "weighted_mape": float(error @ [0.45, 0.55]),
        "stage10_weighted_mape": float(reference_error @ [0.45, 0.55]),
    }


def main():
    torch.set_num_threads(2)
    raw = read_ledger(ISSUE)
    rows = [backtest(raw, issue) for issue in pd.date_range("2014-06-01", "2014-08-01", freq="MS")]
    payload = submission_bytes(forecast(raw))
    archive = (HERE / "tc_comp_predict_table.csv").read_bytes()
    if payload.replace(b"\r\n", b"\n") != archive.replace(b"\r\n", b"\n"):
        raise AssertionError("重训结果与本目录下的实验 CSV 不一致")
    report = {
        "monthly": rows,
        "august_matches_after_replacing_future_with_nan": True,
        "same_csv_after_retraining": True,
        "sha256_crlf": hashlib.sha256(payload).hexdigest(),
    }
    (HERE / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
