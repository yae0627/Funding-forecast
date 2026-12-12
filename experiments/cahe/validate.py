"""Check issue-date isolation, deterministic replay, and the August forecast from raw records."""

import hashlib
import json
import numpy as np
import pandas as pd
import torch

from inputs import HERE, ISSUE, read_ledger, TARGETS
from run import forecast, submission_bytes
from models.flow_dynamics import forecast as scored_forecast


def main():
    torch.set_num_threads(2)
    raw = read_ledger(ISSUE)
    cutoff = pd.Timestamp("2014-08-01")
    # This read filters the transaction table before any per-account or rate aggregation.
    past = read_ledger(cutoff)
    pd.testing.assert_frame_equal(past, raw.loc[raw.index < cutoff])
    original = forecast(past, cutoff)
    perturbed = raw.copy()
    perturbed.loc[cutoff:] = float("nan")
    pd.testing.assert_frame_equal(original, forecast(perturbed, cutoff), check_exact=True)
    actual = raw.loc[original.index, TARGETS]
    error = np.abs(original / actual - 1).mean().to_numpy()
    benchmark = scored_forecast(past, cutoff)
    baseline_error = np.abs(benchmark / actual - 1).mean().to_numpy()
    payload = submission_bytes(forecast(raw))
    archive = (HERE / "tc_comp_predict_table.csv").read_bytes()
    if payload.replace(b"\r\n", b"\n") != archive.replace(b"\r\n", b"\n"):
        raise AssertionError("Re-training did not reproduce the local candidate")
    report = {
        "last_training_day": str(past.index[-1].date()),
        "first_target": str(original.index[0].date()),
        "last_target": str(original.index[-1].date()),
        "mape_purchase": float(error[0]),
        "mape_redeem": float(error[1]),
        "weighted_mape": float(error @ [0.45, 0.55]),
        "stage10_weighted_mape": float(baseline_error @ [0.45, 0.55]),
        "agrees_after_replacing_future_with_nan": True,
        "same_csv_after_retraining": True,
        "sha256_crlf": hashlib.sha256(payload).hexdigest(),
    }
    (HERE / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
