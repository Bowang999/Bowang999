# 支付反欺诈与实时决策

项目网页：<https://bowang999.github.io/Bowang999/payment-fraud/>

用 IEEE-CIS 的 59 万笔线上刷卡交易识别欺诈，再按预期成本决定放行、拦截或送人工审核，最后逐笔重放，核对实时计算和离线计算是否一致。结果来自历史数据，没有上线；成本参数是假设。

| 测试期 118,108 笔 | 结果 |
|---|---|
| LightGBM + 用户历史，平均精确率 | 0.496 ± 0.003（5 个随机种子；不用历史 0.487） |
| GRU / Transformer，调参后 | 0.428 / 0.428，没有超过 LightGBM |
| 风险最高的 1% 中欺诈占比 | 84.8% |
| 每万笔成本，按成本决定 | 23,687 美元，比固定分档的 27,916 省 15.2%（5 个随机种子各算一遍，省 15.2%–23.6%） |
| 逐笔重放与离线计算 | 特征和决定全部一致，分数只有浮点误差 |

**两项补充检验**（规则先锁定，各算一次）：

- 欺诈答案晚 30 天才知道时，平均精确率从 0.496 降到 0.472，每万笔成本从 23,830 升到 25,397 美元（5 个种子平均）；比固定分档仍省 20% 以上。正式结果假定答案当天就知道，偏乐观。
- 以前没有欺诈记录的用户，拦住 51.0% 的欺诈，有记录的是 45.0%；但每拦住 1 笔要误拦约 7 笔正常交易。

表里后三行用的是其中一个种子（42）训练的主模型，它的平均精确率是 0.498。完整说明见 [研究报告](docs/研究报告.md)。

## 数据

数据不包含在本仓库，需要自己下载：

1. 登录 Kaggle，打开 [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data)，先接受比赛规则。
2. 下载 `train_transaction.csv`（约 650 MB）和 `train_identity.csv`（约 25 MB）。官方的 test 文件没有标签，用不到。
3. 放到 `data/ieee-fraud/`。

数据放在别处时，任选一种办法指定位置：

```
python run_all.py --data 数据文件夹 --fraud --smoke      # 运行时指定
```

- 设置环境变量 `FRAUD_DATA_DIR`。
- 把 `configs/local.example.json` 复制成 `configs/local.json`，改里面的 `data_dir`。

缓存和结果的位置也能改：`--cache`、`--out`，或 `FRAUD_CACHE_DIR`、`FRAUD_RESULTS_DIR`。

## 运行

```
pip install -r requirements.txt
python run_all.py --fraud --smoke     # 小样本试运行，4 核 CPU 约 6 分钟，不写进正式结果
python run_all.py                     # 完整实验，第 4–13 步，会覆盖 results/ 里的表和图
python run_all.py --out 新文件夹       # 完整实验，结果写到别处
python -m pytest -q
python src/fraud_service.py --port 8008    # 本机打分服务，要先跑完第 7、8 步
```

第 12 步（调参和 5 个随机种子）在笔记本显卡上约 24 分钟，没有显卡也能跑，但会慢很多。中断后重新运行会接着跑。

重做补充检验：先跑完第 4–13 步，把结果写到新文件夹，再依次运行 `python src/fraud_extra.py lock` 和 `python run_all.py --only 14 15`（两条都要指向同一个结果文件夹和缓存）。本仓库里的正式结果只算过一次，再跑会拒绝覆盖。

`results/fraud_v2/06_old_*.csv` 用到早期版本的逐笔分数，要先跑第 4、5 步才能重新生成；没有时第 6 步会跳过这部分。

## 目录

```
src/s04、s05     早期版本，用作对照
src/s06–s10      数据检查、模型、决策、逐笔重放、图表
src/s11          代理用户拼错的影响
src/s12          调参与 5 个随机种子
src/s13          5 个种子各算一遍成本决策
src/s14、s15     补充检验：答案晚到、新的欺诈者（默认不跑）
src/fraud_*.py   历史特征、策略、本机打分服务
configs/         切分、窗口和成本假设；数据位置的写法示例
results/         结果表和图
tests/           测试，不需要数据
```
