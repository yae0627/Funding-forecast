"""项目路径、matplotlib 中文字体及旧版非虚拟环境的 .pylibs 兼容。

在 src/ 下的脚本里 `import _env` 即可（脚本所在目录会自动进入 sys.path）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / ".pylibs"
if sys.prefix == sys.base_prefix and LIB.is_dir() and str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

# matplotlib 需要一个可写的缓存目录，否则在沙箱里会告警/失败
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "buildtmp" / "mplcache"))

DATA_RAW = ROOT / "data" / "Purchase Redemption Data"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGS = ROOT / "reports" / "figures"
for _p in (PROCESSED, REPORTS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)


def use_cjk_font() -> None:
    """让 matplotlib 正常显示中文。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.dpi"] = 120
    rcParams["savefig.bbox"] = "tight"
