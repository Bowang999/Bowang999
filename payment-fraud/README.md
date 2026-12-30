# 支付反欺诈与实时决策

项目网页：<https://bowang999.github.io/Bowang999/payment-fraud/>

用 IEEE-CIS 的 59 万笔线上刷卡交易识别欺诈，再按预期成本决定放行、拦截或送人工审核，最后逐笔重放，核对实时计算和离线计算是否一致。结果来自历史数据，没有上线；成本参数是假设。

| 测试期 118,108 笔 | 结果 |
|---|---|
| LightGBM + 用户历史，平均精确率 | 0.498（不用历史 0.480） |
| 风险最高的 1% 中欺诈占比 | 84.8% |
| 每万笔成本，按成本决定 | 23,687 美元（固定分档 27,916） |
| 逐笔重放与离线计算 | 特征、分数、决定全部一致 |

完整说明见 [研究报告](docs/研究报告.md)。

## 运行

```
pip install -r requirements.txt
python run_all.py --only 4 5          # 早期版本，用作对照，第一次要先运行
python run_all.py --fraud --smoke     # 小样本试运行，约 2 分钟
python run_all.py --fraud             # 完整实验，4 核 CPU 约 25 分钟
python -m pytest -q
python src/fraud_service.py --port 8008
```

**数据**：登录 Kaggle，从 IEEE-CIS Fraud Detection 比赛页面下载 `train_transaction.csv` 和 `train_identity.csv`，放到 `data/ieee-fraud/`。数据不包含在本仓库。

## 目录

```
src/s04、s05     早期版本
src/s06–s10      数据检查、模型、决策、逐笔重放、图表
src/fraud_*.py   历史特征、策略、本机打分服务
configs/         切分、窗口和成本假设
results/         结果表和图
```
