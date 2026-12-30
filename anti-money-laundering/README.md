# 反洗钱监测与调查助手（合成数据）

项目网页：<https://bowang999.github.io/Bowang999/anti-money-laundering/>

用 IBM 公开的**合成**银行交易，回答两个问题：

1. 同样的告警预算下，资金网络和图神经网络能不能发现表格模型漏掉的风险？
2. 大模型能不能在证据约束下整理调查报告，而不编造？

| HI-Small 测试期（134.6 万笔，1,495 笔洗钱） | 平均精确率 | 每日 500 条告警召回 |
|---|---|---|
| LightGBM，仅交易属性 | 0.070 | 15.2% |
| + 账户历史 | 0.618 | 58.5% |
| + 资金网络特征 | 0.626 | 58.8% |
| 神经网络 + 账户历史，无图 | 0.572 | 53.9% |
| GraphSAGE + 账户历史 | 0.590 | 56.9% |

账户历史贡献最大；图有增量，但图神经网络没有超过 LightGBM。完整分析见 [研究报告](docs/研究报告.md)。

## 运行

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py --smoke     # 演示数据，约 2 分钟，不需要下载
python -m pytest -q
python run_all.py --full      # 需要 IBM 数据
```

**数据**：登录 Kaggle，从 `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` 下载 `HI-Small_Trans.csv`（可选 `LI-Small_Trans.csv`），放到 `data/raw/`。许可 CDLA-Sharing-1.0。数据不包含在本仓库。

**大模型**：需要本机 Ollama 和 `qwen2.5:7b`，运行 `python run_all.py --llm`。模型名和端口在 `configs/default.json` 里改。没有大模型时，规则模板可以单独使用。

## 目录

```
configs/   实验配置（HI-Small、LI-Small、演示）
src/       data 适配器 | features 特征 | tabular 表格模型 | gnn 图模型 | evaluate 评估 | tools 只读工具 | verify 核验 | agent 调查助手 | figures 图
tests/     回归测试
results/   每个数据集一个文件夹：指标表。逐案报告在运行后生成
figures/   图
docs/      研究报告
```

## 边界

数据是合成的，结果不代表真实银行。分数只是风险提示，不认定违法；助手不能处置账户，也不会提交可疑交易报告。
