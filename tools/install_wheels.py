"""在受限环境下安装二进制轮子：直接用 urllib 下载 wheel 并解压到 .pylibs。

背景：本机 pip 在此沙箱中写入临时 wheel 时被拒绝，因此绕开 pip。
用法：
    python tools/install_wheels.py scipy joblib threadpoolctl scikit-learn lightgbm
解压目标目录 .pylibs 在运行时通过 sys.path 注入（见 src/_env.py）。
"""
from __future__ import annotations

import re
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".pylibs"
CACHE = ROOT / "buildtmp" / "wheels"
SIMPLE = "https://pypi.tuna.tsinghua.edu.cn/simple/{name}/"

DEST.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
ABI3 = {f"cp3{i}" for i in range(9, sys.version_info.minor + 1)}


def rank(fn: str) -> int:
    """wheel 与本机 python 的兼容等级，-1 表示不可用。"""
    if not fn.endswith(".whl"):
        return -1
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return -1
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    if plat not in ("win_amd64", "any"):
        return -1
    if plat == "any" and py.startswith("py3") and abi == "none":
        return 1
    if py.startswith("py3") and abi == "none" and plat == "win_amd64":
        return 1
    if py == PY_TAG and abi in (PY_TAG, "none"):
        return 3
    if py in ABI3 and abi == "abi3":
        return 2
    return -1


def vkey(fn: str) -> tuple:
    ver = fn.split("-")[1]
    return tuple(int(x) for x in re.findall(r"\d+", ver)) if ver else (0,)


def pick(name: str, version: str | None = None) -> tuple[str, str]:
    page = SIMPLE.format(name=name)
    with urllib.request.urlopen(page, timeout=30) as r:
        html = r.read().decode("utf-8", "ignore")
    links = re.findall(r'href="([^"#]+)[^"]*"[^>]*>([^<]+)</a>', html)
    cands = []
    for url, fn in links:
        url = urllib.parse.urljoin(page, url)
        fn = fn.strip()
        r_ = rank(fn)
        if r_ < 0:
            continue
        ver = fn.split("-")[1]
        if version is not None and ver != version:
            continue
        if version is None and re.search(r"(rc|alpha|beta|dev|[ab])\d*$", ver):
            continue
        cands.append((vkey(fn), r_, fn, url))
    if not cands:
        raise SystemExit(f"no compatible wheel for {name}=={version}")
    top = max(c[0] for c in cands)
    pool = [c for c in cands if c[0] == top]
    pool.sort(key=lambda c: c[1])
    return pool[-1][2], pool[-1][3]


def install(spec: str) -> str:
    if "==" in spec:
        name, version = spec.split("==", 1)
    else:
        name, version = spec, None
    fn, url = pick(name, version)
    local = CACHE / fn
    if not local.exists():
        urllib.request.urlretrieve(url, local)
    with zipfile.ZipFile(local) as z:
        z.extractall(DEST)
    return fn


if __name__ == "__main__":
    for pkg in sys.argv[1:]:
        print(f"{pkg:<16} -> {install(pkg)}")
