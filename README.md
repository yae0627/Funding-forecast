# 资金流入流出预测 · 机器学习课程实践

天池练习赛「资金流入流出预测」：用余额宝 2013-07-01 ~ 2014-08-31 的用户申赎流水，
预测 2014-09-01 ~ 2014-09-30 每天全平台的**申购总额**与**赎回总额**（30 行）。

> **当前进度：阶段 0（环境准备）完成。**
> 阶段 1 及以后逐步推进，每一步先讨论清楚再写代码，不提前产出后面的内容。

## 任务全景（六个阶段）

| 阶段 | 要解决的问题 | 产出 |
|---|---|---|
| **0 环境准备** | 跑得起来：解释器、依赖、数据可读、输出可写 | `src/env_check.py` 自检通过 |
| 1 数据理解 | 四张表各是什么、字段什么含义、哪些字段值得用 | 字段取舍清单 + 日级目标表 |
| 2 探索分析 | 趋势/周内/月初月末/节假日/异常点长什么样 | 结论清单 → 特征假设 |
| 3 特征工程 | 日历、滞后、滚动、节假日、外部变量特征 | 训练/验证特征矩阵 |
| 4 模型与验证 | 基线 vs 机器学习模型，谁更稳 | 2014-08 验证误差对比 |
| 5 30 天预测 | 递推还是直接多步，如何生成提交文件 | `submission.csv` + 自检 |
| 6 报告复盘 | 把过程写成课程报告 | `docs/report/` |

## 目录（当前只有环境准备相关）

```
ML_exp/
├─ data/Purchase Redemption Data/   原始五份 csv（只读，不改动）
├─ docs/                            课程材料（指导书、课上讲解、注册指南、报告模板 zip）
├─ src/
│  ├─ _env.py                       路径常量 + .pylibs 注入 + 中文字体
│  └─ env_check.py                  阶段 0 自检脚本
├─ tools/install_wheels.py          pip 不可用时的 wheel 安装器
├─ requirements.txt                 实测版本清单
├─ .pylibs/                         额外依赖（scipy / scikit-learn / lightgbm …）
└─ buildtmp/                        缓存与临时文件（不入库）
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

## 远程仓库

- 地址：<https://github.com/yae0627/Funding-forecast>（public）
- 本目录已 `git init`，是独立仓库（外层 `C:\Users\11053` 那个仓库与本项目无关）
- 日常同步（本机 Git 的 schannel 与 credential helper 在沙箱里不可用，脚本已绕过）：

```powershell
powershell tools\gh_push.ps1                        # 只推送
powershell tools\gh_push.ps1 -Message "阶段1：..."    # 提交 + 推送
```

不入库的内容（见 `.gitignore`）：`data/`（151 MB 赛题数据）、`docs/` 下的课程 PDF/Word、
`.pylibs/`、`buildtmp/`。需要这些文件时从本地或课程平台获取。

## 全程约定

- 金额单位统一为**分**（1 万元 = 1e6 分）；计算用分，讲人话时换算成万元。
- 时间顺序切分，绝不随机打乱；验证窗口长度要与预测跨度一致（30 天）。
- 滞后 / 滚动特征先 `shift(1)` 再 `rolling`，避免用到未来信息。
