"""阶段 0：环境自检。

只做一件事：确认"接下来能顺利跑代码"。不读全量数据、不做分析。

检查项：
  1. Python 版本与第三方库（numpy / pandas / matplotlib / scipy / sklearn / lightgbm）
  2. 四张原始数据文件是否齐全、编码与表头是否能被 pandas 正确读取
  3. 输出目录是否可写
  4. matplotlib 中文字体是否可用（后面画图会用到）

运行：python src/env_check.py
"""
from __future__ import annotations

import importlib
import platform
import sys

import _env  # noqa: F401  —— 负责把 .pylibs 注入 sys.path

OK, BAD = "OK ", "FAIL"


def line(title: str) -> None:
    print("\n" + "-" * 66)
    print(title)
    print("-" * 66)


# ---------------------------------------------------------------- 1. 解释器
line("1. Python")
print(f"  版本      : {sys.version.split()[0]}")
print(f"  解释器    : {sys.executable}")
print(f"  系统      : {platform.system()} {platform.release()}")
print(f"  .pylibs   : {_env.LIB}  (存在={_env.LIB.is_dir()})")

# ------------------------------------------------------------------ 2. 依赖
line("2. 第三方库")
REQUIRED = ["numpy", "pandas", "matplotlib"]
OPTIONAL = ["scipy", "sklearn", "joblib", "lightgbm"]
missing_required = []
for name in REQUIRED + OPTIONAL:
    try:
        mod = importlib.import_module(name)
        print(f"  {name:<12} {getattr(mod, '__version__', '?'):<12} {OK}")
    except Exception as exc:  # noqa: BLE001
        tag = "必需" if name in REQUIRED else "可选"
        print(f"  {name:<12} {'-':<12} {BAD}  ({tag}，{type(exc).__name__})")
        if name in REQUIRED:
            missing_required.append(name)

# ------------------------------------------------------------------ 3. 数据
line("3. 原始数据（只读表头 + 2 行，不加载全量）")
import pandas as pd  # noqa: E402

FILES = {
    "user_balance_table.csv": "核心表：用户日级申赎流水",
    "user_profile_table.csv": "用户画像",
    "mfd_day_share_interest.csv": "余额宝万份收益",
    "mfd_bank_shibor.csv": "银行间拆借利率",
    "comp_predict_table.csv": "提交格式样例",
}
data_ok = True
for fname, desc in FILES.items():
    path = _env.DATA_RAW / fname
    if not path.exists():
        print(f"  {fname:<28} {BAD}  文件不存在")
        data_ok = False
        continue
    try:
        head = pd.read_csv(path, nrows=2)
        size_mb = path.stat().st_size / 1024 / 1024
        print(f"  {fname:<28} {OK}  {size_mb:7.1f} MB  {len(head.columns):2d} 列  {desc}")
        print(f"      列名: {', '.join(map(str, head.columns))}")
    except Exception as exc:  # noqa: BLE001
        print(f"  {fname:<28} {BAD}  读取失败: {type(exc).__name__}: {exc}")
        data_ok = False

# ------------------------------------------------------------------ 4. 输出
line("4. 输出目录")
for d in (_env.PROCESSED, _env.REPORTS, _env.FIGS):
    probe = d / ".write_test"
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        print(f"  {str(d):<60} {OK}")
    except Exception as exc:  # noqa: BLE001
        print(f"  {str(d):<60} {BAD}  {type(exc).__name__}")

# ------------------------------------------------------------------ 5. 字体
line("5. matplotlib 中文字体")
try:
    import matplotlib  # noqa: F401
    from matplotlib import font_manager

    wanted = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    found = {f.name for f in font_manager.fontManager.ttflist}
    hit = [w for w in wanted if w in found]
    print(f"  可用中文字体: {hit if hit else '未找到（画图时会显示方块，需要安装 SimHei）'}")
    print(f"  {OK if hit else BAD}")
except Exception as exc:  # noqa: BLE001
    print(f"  {BAD}  {type(exc).__name__}: {exc}")

# ------------------------------------------------------------------ 结论
line("结论")
problems = []
if missing_required:
    problems.append(f"缺少必需库: {missing_required}")
if not data_ok:
    problems.append("原始数据不完整或不可读")
print("  环境就绪，可以开始阶段 1。" if not problems else f"  存在待解决问题: {problems}")
sys.exit(0 if not problems else 1)
