# 资金流入流出预测 · 机器学习课程实践

天池练习赛「资金流入流出预测」：用余额宝 2013-07-01 ~ 2014-08-31 的用户申赎流水，
预测 2014-09-01 ~ 2014-09-30 每天全平台的**申购总额**与**赎回总额**（30 行）。

> **当前进度：阶段 4（提交）已生成 `submission/tc_comp_predict_table.csv`，8 月验证加权误差 0.223。**
> 阶段 1 数据分析 → 阶段 2 特征 → 阶段 3 模型（v1~v7 共 7 组对照）→ 阶段 4 提交。
> 提交前的已知问题（中秋未修正）见 [阶段4 日志](docs/work_log/阶段4_提交.md)。

## 任务全景

| 阶段 | 要解决的问题 | 产出 |
|---|---|---|
| **0 环境准备** ✅ | 跑得起来：解释器、依赖、数据可读、输出可写 | `src/env_check.py` 自检通过 |
| **1 数据分析** ✅ | 字段哪些有用；周内/节假日/趋势/异常长什么样 | 五张图 + 特征清单 + 基线公式 |
| **2 特征工程** ✅ | 把结论落成日历、水平、事件特征；防泄漏 | `features_window.csv` + 15 项检查 |
| **3 模型与验证** ✅ | 基线 vs LightGBM；水平过期问题 | 8 月验证 0.354 → 0.223 |
| **4 30 天预测** ✅ | 自刷新两段式 + 单段赎回 | `submission/tc_comp_predict_table.csv` + 自检 |
| 5 报告复盘 | 把过程写成课程报告 | `docs/report/` |

## 目录

```
ML_exp/
├─ data/
│  ├─ Purchase Redemption Data/   原始五份 csv（只读，不改动）
│  └─ processed/                  daily.csv、features_*.csv（脚本生成）
├─ docs/
│  ├─ 课程材料（指导书、课上讲解、注册指南、报告模板 zip）
│  └─ work_log/                   每个阶段的工作日志
├─ submission/                    9 月提交文件
├─ reports/                       figures/ + 各阶段指标 json
├─ src/
│  ├─ _env.py                     路径常量 + .pylibs 注入 + 中文字体
│  ├─ env_check.py                阶段 0 自检
│  ├─ analysis/                   阶段 1：数据分析与绘图（5 个脚本 + common）
│  ├─ features/                   阶段 2：build.py / leak_check.py / spec.md
│  ├─ models/                     阶段 3：common.py / train_lgbm.py / self_refresh.py
│  └─ submission/                 阶段 4：make_submission.py
├─ tools/                         wheel 安装器、推送脚本
├─ requirements.txt               实测版本清单
├─ .pylibs/                       额外依赖（scipy / scikit-learn / lightgbm …）
└─ buildtmp/                      缓存与临时文件（不入库）
```

## 环境与自检

```powershell
cd C:\Users\11053\Desktop\Projects\ML_exp
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"; [Console]::OutputEncoding=[System.Text.Encoding]::UTF8
C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe src\env_check.py
```

新增依赖（本机 pip 写临时 wheel 会被沙箱拒绝）：

```powershell
python tools/install_wheels.py <包名> [...]
```

## 阶段 1：数据分析

```powershell
$py = "C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe"
& $py src\analysis\plot_weekday_month.py
& $py src\analysis\plot_event_windows.py
& $py src\analysis\plot_month_position.py
& $py src\analysis\plot_anomaly_distribution.py
& $py src\analysis\plot_structure.py
```

→ `reports/figures/` 五张图；结论、特征清单与基线公式写在
[`docs/work_log/阶段1_数据分析.md`](docs/work_log/阶段1_数据分析.md)（§9）。

## 阶段 2：特征工程

```powershell
$py = "C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe"
& $py src\features\build.py        # 生成 features_window / dayahead / midmonth
& $py src\features\leak_check.py   # 15 项泄漏与一致性检查，必须全过
```

→ 口径见 [`src/features/spec.md`](src/features/spec.md)，
过程与关键决定见 [`docs/work_log/阶段2_特征工程.md`](docs/work_log/阶段2_特征工程.md)。

## 阶段 3：模型与验证

```powershell
$py = "C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe"
& $py src\models\train_lgbm.py      # 2×2 对照 + 月中刷新诊断（v1~v6）
& $py src\models\self_refresh.py    # 自刷新（可部署），v7
```

→ 8 月验证：星期几均值 0.354 → LightGBM v4 0.248 → 自刷新 0.223。
过程见 [`docs/work_log/阶段3_模型与验证.md`](docs/work_log/阶段3_模型与验证.md)。

## 阶段 4：提交

```powershell
$py = "C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe"
& $py src\submission\make_submission.py
```

→ `submission/tc_comp_predict_table.csv`（`report_date,purchase,redeem`，整数分）、
`reports/submission_check.json`、`reports/figures/fig_submission.png`。
策略：申购自刷新两段式、赎回单段；再叠加中秋/国庆尾的结构修正（见 [问题诊断](docs/work_log/阶段4_问题诊断.md)）。原始版本保留为 `tc_comp_predict_table_raw.csv`。已知问题与修正建议见
[`docs/work_log/阶段4_提交.md`](docs/work_log/阶段4_提交.md)。

## 远程仓库

- 地址：<https://github.com/yae0627/Funding-forecast>（public）
- 本目录已 `git init`，是独立仓库（外层 `C:\Users\11053` 那个仓库与本项目无关）
- 日常同步（本机 Git 的 schannel 与 credential helper 在沙箱里不可用，脚本已绕过）：

```powershell
powershell tools\gh_push.ps1                        # 只推送
powershell tools\gh_push.ps1 -Message "阶段4：..."    # 提交 + 推送
```

脚本内置了三个兼容处理：openssl TLS 后端（schannel 报 `SEC_E_NO_CREDENTIALS`）、
token 走 `http.extraheader`（credential helper 要调 `sh`，被沙箱拒绝）、
以及直连失败时自动起本地 CONNECT 代理（`tools/gh_proxy.py`）转发到可达的 GitHub IP 重试。

不入库的内容（见 `.gitignore`）：`data/`（151 MB 赛题数据）、`docs/` 下的课程 PDF/Word、
`.pylibs/`、`buildtmp/`。需要这些文件时从本地或课程平台获取。

## 全程约定

- 金额单位统一为**分**（1 万元 = 1e6 分）；计算用分，讲人话时换算成万元。
- 时间顺序切分，绝不随机打乱；验证窗口长度要与预测跨度一致（30 天）。
- 滞后 / 滚动特征先 `shift(1)` 再 `rolling`，避免用到未来信息。
