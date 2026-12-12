"""生成 2014 年 9 月全平台预测、日历对照、格式自检和预测图。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import _env
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from models.calendar_flow import TARGETS, load_history
from models.cashflow_profile import forecast_versions

SUB_DIR = _env.ROOT / "submission"
START = pd.Timestamp("2014-09-01")


def submission_table(pred: pd.DataFrame) -> pd.DataFrame:
    table = pred[TARGETS].round().astype("int64")
    table.insert(0, "report_date", pred.index.strftime("%Y%m%d").astype(int))
    return table.reset_index(drop=True)


def main() -> None:
    history = load_history()
    hist = history.loc[history.index < START]
    versions = forecast_versions(hist, START)
    raw = submission_table(versions["stage8_online121"])
    previous = submission_table(versions["stage12_online131"])
    online = submission_table(versions["stage10_online135"])
    sub = submission_table(versions["candidate"])
    payload = sub.to_csv(index=False, header=False, lineterminator="\r\n").encode("ascii")
    lines = payload.splitlines()
    recent = hist[TARGETS].tail(90).median()
    dates = pd.to_datetime(sub.report_date.astype(str), format="%Y%m%d")
    checks = {
        "rows_30": len(sub) == 30,
        "date_contiguous": pd.DatetimeIndex(dates).equals(pd.date_range(START, periods=30)),
        "no_nan": bool(sub.notna().all().all()),
        "non_negative": bool((sub[TARGETS] >= 0).all().all()),
        "integer_dtype": all(pd.api.types.is_integer_dtype(sub[c]) for c in TARGETS),
        "magnitude_ok": all(sub[c].between(0.3 * recent[c], 2.5 * recent[c]).all()
                            for c in TARGETS),
        "no_header": lines[0].split(b",")[0] == b"20140901",
        "no_bom": not payload.startswith(b"\xef\xbb\xbf"),
        "line_count_30": len(lines) == 30,
        "three_fields_each_line": all(len(row.split(b",")) == 3 and
                                      all(x.isdigit() for x in row.split(b",")) for row in lines),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"提交自检失败 {failed}")

    august = hist.loc["2014-08", TARGETS].mean()
    summary = {}
    for col in TARGETS:
        summary[f"{col}_total_wan"] = float(sub[col].sum() / 1e6)
        summary[f"{col}_mean_wan"] = float(sub[col].mean() / 1e6)
        summary[f"aug_{col}_mean_wan"] = float(august[col] / 1e6)
        summary[f"raw_{col}_mean_wan"] = float(raw[col].mean() / 1e6)
        summary[f"stage10_{col}_mean_wan"] = float(online[col].mean() / 1e6)
        summary[f"stage12_{col}_mean_wan"] = float(previous[col].mean() / 1e6)
        summary[f"{col}_vs_aug"] = float(sub[col].mean() / august[col] - 1)
    report = {
        "model": "cashflow_profile", "previous_candidate_commit": "e776a61",
        "previous_candidate_score": 131, "online_reference_commit": "781b276",
        "online_reference_score": 135, "candidate_online_score": None,
        "as_of": str(hist.index[-1].date()),
        "raw_variant": "calendar_flow/full (121/300)", "checks": checks, "summary": summary,
        "sha256_crlf": hashlib.sha256(payload).hexdigest(),
        "sha256_lf": hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest(),
        "head": sub.head(3).to_dict("records"), "tail": sub.tail(3).to_dict("records"),
    }

    _env.use_cjk_font()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, col, label, color in zip(axes, TARGETS, ["申购", "赎回"], ["#156577", "#a14d34"]):
        ax.plot(dates, previous[col] / 1e6, "--", color="#a1a1a1", label="上版 131 分")
        ax.plot(dates, online[col] / 1e6, color="#465d89", lw=1.4, label="历史最佳 135 分")
        ax.plot(dates, sub[col] / 1e6, "-o", ms=3, color=color, label="本轮候选")
        ax.axhline(august[col] / 1e6, color="#555555", ls=":", label="8 月实际日均")
        ax.axvspan(pd.Timestamp("2014-09-06"), pd.Timestamp("2014-09-08"), color="#eadfbe", alpha=.5)
        ax.set_ylabel(f"{label}（万元）")
        ax.grid(axis="y", alpha=.2)
    axes[-1].set_xlim(dates.iloc[0], dates.iloc[-1])
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25, 30]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[0].set_title("2014 年 9 月资金预测（阴影为中秋假期）", loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))

    # 先完整生成并验证，再替换正式文件。竞赛文件最后发布。
    SUB_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=SUB_DIR) as tmp:
        stage = Path(tmp)
        fig.savefig(stage / "fig_profile_submission.png", dpi=140)
        plt.close(fig)
        (stage / "submission_check.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raw.to_csv(stage / "tc_comp_predict_table_raw.csv", index=False, header=False,
                   lineterminator="\r\n")
        (stage / "tc_comp_predict_table.csv").write_bytes(payload)
        if (stage / "tc_comp_predict_table.csv").read_bytes() != payload:
            raise OSError("暂存提交文件与已校验的 CSV 字节不一致")
        for dest in [_env.FIGS / "fig_profile_submission.png", _env.REPORTS / "submission_check.json",
                     SUB_DIR / "tc_comp_predict_table_raw.csv", SUB_DIR / "tc_comp_predict_table.csv"]:
            (stage / dest.name).replace(dest)
    print(f"{len(checks)} 项检查通过，已写出 {SUB_DIR / 'tc_comp_predict_table.csv'}")
    print(f"预测日均申购 {summary['purchase_mean_wan']:.1f} 万元，"
          f"赎回 {summary['redeem_mean_wan']:.1f} 万元")


if __name__ == "__main__":
    main()
