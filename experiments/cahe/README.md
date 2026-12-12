# 日历与神经网络集成实验

**本分支的实验文件是 [tc_comp_predict_table.csv](tc_comp_predict_table.csv)**。它按日期输出 2014 年 9 月的申购、赎回金额，单位为分。文件共 30 行，无表头、无 BOM。本次重训的天池实分待评。[已验证的 135 分版本](https://github.com/yae0627/Funding-forecast/blob/cd0f4254ef1a6b8c0e91d575c0aedf62e309ab9d/submission/tc_comp_predict_table.csv)

本实验独立实现并重训公开的 CAHE 方案，使用本仓库的赛题流水、收益率、银行间拆借利率和日历。公开作者报告的 **157.1242** 对应其归档文件。本次训练只使用截至 2014 年 8 月 31 日的观测及已知日历。训练与生成脚本不下载第三方模型权重，也不读取其他预测文件。[CAHE 参考实现与成绩说明](https://github.com/wonder37-debug/fund-flow-forecast/tree/5d8150a5db413a9e5b06e03cbe3b2fcd5e3dedbe)

## 核验结果

- 从原始数据独立训练后，按日期与公开归档对齐。金额四舍五入到分，30 天赎回全部相同，申购有 12 天相同。申购相对归档的平均绝对差为 0.0383%，单日最大差为 0.1533%。这些数字衡量两份预测之间的差异。[参考归档所在提交](https://github.com/wonder37-debug/fund-flow-forecast/tree/5d8150a5db413a9e5b06e03cbe3b2fcd5e3dedbe/release)
- 本次重训的九月日均申购为 271.07 万元，日均赎回为 260.30 万元。重复训练并校验 CSV。Git 使用 LF，脚本输出 CRLF，两种换行的摘要见 [run_check.json](run_check.json)。

### 固定配置下的历史表现

每次从月初前一天可见的流水和利率从头训练，分别预测未来 30 天，按申购 45%、赎回 55% 计算平均绝对相对误差。三次历史检验中，实验版的误差均高于阶段 10。八月另将起报日起的观测值全部替换为缺失值，重算结果逐项相同。[各次训练与验证日期、指标](validation.json)

| 起报日 | 135 分版加权误差 | 实验版加权误差 | 实验版申购误差 | 实验版赎回误差 |
|---|---:|---:|---:|---:|
| 2014-06-01 | 18.63% | 21.15% | 16.44% | 25.01% |
| 2014-07-01 | 12.42% | 20.40% | 19.63% | 21.03% |
| 2014-08-01 | 13.88% | 16.17% | 13.44% | 18.41% |

## 在仓库根目录复现

将赛题原始 CSV 放在 `data/Purchase Redemption Data/` 下。使用独立的 CPython 3.11 CPU 环境运行。下列命令从头训练并重建本目录的实验文件。

```bash
uv venv --python 3.11 buildtmp/cahe-env
uv pip install --python buildtmp/cahe-env/bin/python -r experiments/cahe/requirements.txt
uv pip install --python buildtmp/cahe-env/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 buildtmp/cahe-env/bin/python experiments/cahe/run.py
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 buildtmp/cahe-env/bin/python experiments/cahe/validate.py
```

运行 `validate.py` 时会再训练一次九月模型，并对照本目录已有 CSV。神经网络使用固定随机种子，计算平台和线性代数库的差异仍可能影响末位取整。原项目 `src/submission/make_submission.py` 的输出位置为 `submission/`，对应已实测的 135 分版。

## 模型与来源

- 申购端采用日历最小二乘回归。普通日以 90% 线性回归、5% 变量注意力网络和 5% 多层感知机加权，假日、调休和假期前后三天使用线性回归。每个神经网络用五个固定随机种子训练，训练样本的未来 30 天标签均止于预测起点之前。[天池教学案例第 5、6 讲](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline/tree/7842700e4c4bcac7bb957009589df192275583db) · [iTransformer 论文](https://arxiv.org/abs/2310.06625)
- 赎回端对 CatBoost、LightGBM、末值中心化线性网络和共享上下文网络等权平均。相似的周末连休与调休日按先前同类日期调整，落在工作日的假期再参考历史假期与前 28 天均值的比率。[NLinear 论文](https://arxiv.org/abs/2205.13504) · [SOFTS 论文](https://arxiv.org/abs/2404.14197)
