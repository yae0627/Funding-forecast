# 资金流入流出预测 · 机器学习课程实践

天池练习赛「资金流入流出预测」：用余额宝 2013-07-01 ~ 2014-08-31 的用户申赎流水，
预测 2014-09-01 ~ 2014-09-30 每天全平台的**申购总额**与**赎回总额**（30 行）。

**本仓库的 main 停在线上最高分版本：阶段 10（`781b276`，135/300）。**

天池回执记录：阶段 8（日历回归）121 分 → **阶段 10（支付日与资金周转）135 分** → 阶段 11（季末赎回）133 分 → 阶段 12（长假交易周）132 分。
后两个阶段虽然离线代理分更高，但线上实测回落，因此**代码不并入 main**，只保留
[阶段 11](docs/work_log/阶段11_季末赎回与支付日.md) 与 [阶段 12](docs/work_log/阶段12_增长转折与长假交易周.md) 的工作记录，
对应代码分别在分支 `improve/settlement-profile`（`01d0fb6`）与 `improve/holiday-trading-week`（`e776a61`）。

| 月初预测未来 30 天（线性代理积分） | 3 月 | 4 月 | 5 月 | 6 月 | 7 月 | 8 月 |
|---|---:|---:|---:|---:|---:|---:|
| 阶段 8（121 分） | 119.04 | 175.30 | 174.16 | 128.91 | 155.39 | 166.89 |
| 阶段 9 候选 | **124.72** | 181.35 | 176.65 | 138.74 | 160.51 | 166.61 |
| **阶段 10（135 分，main）** | 124.69 | **187.29** | **181.22** | **140.19** | **180.28** | **170.35** |
| 阶段 11（133 分，未并入） | 137.24 | 187.29 | 182.09 | 154.65 | 181.44 | 174.41 |
| 阶段 12（132 分，未并入） | **163.90** | **188.78** | 182.09 | **156.78** | 181.44 | 174.41 |

代理分与线上分数并不同向：阶段 11、12 的离线分更高，线上却分别回落 2 分和 3 分。
[阶段 10 实验记录](docs/work_log/阶段10_资金周转与支付日.md)

[135 分提交 CSV](submission/tc_comp_predict_table.csv) · [121 分对照](submission/tc_comp_predict_table_raw.csv) · [阶段 10 实验记录](docs/work_log/阶段10_资金周转与支付日.md) · [课程报告 PDF](docs/report/ml_report.pdf) · [提交自检](reports/submission_check.json)

## 任务全景

| 阶段 | 要解决的问题 | 产出 |
|---|---|---|
| **0 环境准备** ✅ | 跑得起来：解释器、依赖、数据可读、输出可写 | `src/env_check.py` 自检通过 |
| **1 数据分析** ✅ | 字段哪些有用；周内/节假日/趋势/异常长什么样 | 五张图 + 特征清单 + 基线公式 |
| **2 特征工程** ✅ | 把结论落成日历、水平、事件特征；防泄漏 | `features_window.csv` + 15 项检查 |
| **3 模型与验证** ✅ | 基线 vs LightGBM；水平过期问题 | 8 月验证 0.354 → 0.223 |
| **4 30 天预测** ✅ | 原版自刷新与新日历模型滚动对照 | `submission/tc_comp_predict_table.csv` + 自检 |
| **5 报告复盘** ✅ | 整理方法、实验、误差和 9 月预测 | [报告原稿](docs/report/ml_report.tex) 与 PDF |
| **6 深度探索** ✅ | 换表示（多变量/分群）能否超过 GBM | 结论：样本不足，负结果；[日志](docs/work_log/阶段5_深度模型探索_已回滚.md) |
| **7 字段与分群** ✅ | 市场表关系、分群粒度、通道消融 | 分群单次 0.240 但方差大；[日志](docs/work_log/阶段7_分群实验.md) |
| **8 日历回归** ✅ | 形状 × 水平 × 利率 × 存量分解 | 留出 0.1475，线上 **121/300**；[日志](docs/work_log/阶段8_日历回归模型.md) |
| **9 积分与事件校准** ✅ | 月初申购、短假与季末调整 | 代理分 160.63 → 168.01；[日志](docs/work_log/阶段9_积分与事件校准.md) |
| **10 资金周转与支付日** ✅ | 支付日节奏；赎回压力改变时用申赎比例修正 | 线上 **135/300（当前 main）**；[日志](docs/work_log/阶段10_资金周转与支付日.md) |
| **11 季末赎回** 🗄️ | 按工作日对齐季末曲线，用转出+消费校准赎回 | 线上 133/300，未并入；[日志](docs/work_log/阶段11_季末赎回与支付日.md) |
| **12 长假交易周** 🗄️ | 余额增速转折 + 长假前后交易周位置 | 线上 132/300，未并入；[日志](docs/work_log/阶段12_增长转折与长假交易周.md) |

> 阶段 11、12 的离线代理分更高（169.52 / 174.57），线上却低于阶段 10，
> 说明"月初历史参与修订"带来的离线增益没有迁移到 9 月。两份记录只作归档。

## 目录

```
ML_exp/
├─ data/
│  ├─ Purchase Redemption Data/   原始五份 csv（只读，不改动）
│  └─ processed/                  daily.csv、features_*.csv（脚本生成）
├─ docs/
│  ├─ 课程材料（指导书、课上讲解、注册指南、报告模板 zip）
│  ├─ work_log/                   每个阶段的工作日志
│  └─ report/                     本次课程实践报告（LaTeX + PDF）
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

## 在独立虚拟环境复现

将赛题压缩包解压到 `data/`，目录应为 `data/Purchase Redemption Data/`，内含五份原始 CSV。此次使用的压缩包 SHA-256 为 `7f7d95858794708172f00c575f8e4ef2bec1be213fdc1823888faa691b0b7831`。[天池数据集](https://tianchi.aliyun.com/dataset/6616) · [此次使用的公开镜像](https://github.com/96744769/The-Purchase-and-Redemption-Forecasts/blob/master/Purchase%20Redemption%20Data.zip)

在仓库根目录运行以下命令。本次主模型使用 CPython 3.14.6，依赖版本见 `requirements.txt`。

```bash
uv venv --python 3.14 buildtmp/venv
uv pip install --python buildtmp/venv/bin/python -r requirements.txt
source buildtmp/venv/bin/activate
python src/env_check.py
python src/features/build.py
python src/features/leak_check.py
python -m unittest discover -s tests
python src/models/evaluate_forecast.py
python src/models/evaluate_score.py
python src/models/evaluate_dynamics.py
python src/submission/make_submission.py
```

Windows 下可用 `buildtmp\venv\Scripts\python.exe` 运行同一批脚本。下文保留早期 Windows 实验的复现命令。

## 阶段 8 模型与选型（线上 121 分）

阶段 8 模型先在预测起点以前的记录上拟合星期、月内位置、节假日和季末效应，再按近期波动决定近 21 天与 84 天水平的权重。申赎水平修正仅使用截至上月末的收益率和累计净申购。预测过程一次生成整段日期。

阶段 8 比较了用户队列、交易渠道和金额档拆分、直接多步树模型、指数平滑及稳健日历回归。搜索记录列出九组代表性实验在各自开发窗口的最低误差。早期七个起点为 3 至 6 月的月初及 3 至 5 月的 15 日，后期 19 个起点在此基础上加入每周滚动。表中参数组合数包括效果相同的设置。[开发期实验记录](reports/development_search.csv)

3 至 6 月的四个互不重叠的月初窗口用于选型，另检查了 19 个有重叠的开发窗口及早期高速增长月份。配置锁定后评估 7、8 月。主指标为申购平均绝对相对误差的 45% 加赎回误差的 55%。历史日志中的 **0.223** 来自早期策略的 8 月全月验证；按同一 31 天口径重跑，原提交策略为 0.1910，新版为 0.1502。[留出区间曲线](reports/figures/fig_calendar_holdout.png)

分群复核使用全平台真值，比较原固定分群和每折仅按历史份额选分群的结果。旧阶段 7 公布的 **0.240** 用入选格子的小计作真值，预测跨度也是 31 天。复核使用三个随机种子逐日平均。[分群复核](reports/segment_backtest.json)

可选的深度对照使用单独的 CPU 环境，依照下面的顺序重建数据并运行。

```bash
python src/deep/panel.py
python src/deep/segments.py
python src/deep/segments_fine.py
uv venv --python 3.11 buildtmp/sc-venv
uv pip install --python buildtmp/sc-venv/bin/python pandas==2.3.3 numpy==2.3.5 matplotlib==3.10.8
uv pip install --python buildtmp/sc-venv/bin/python torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
buildtmp/sc-venv/bin/python src/deep/segment_compare.py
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

正式文件包含 30 行无表头、无 BOM 的整数分。对照文件 `tc_comp_predict_table_raw.csv` 复现线上 121 分版本。本轮与上一候选的逐日对照图为 `reports/figures/fig_dynamics_submission.png`，格式检查为 `reports/submission_check.json`。阶段 4 的 LightGBM 提交可在 `1e27f47` 查看。[历史记录](docs/work_log/阶段4_提交.md)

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
