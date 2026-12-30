# 中文评论内容审核

项目网页：<https://bowang999.github.io/Bowang999/content-review/>

用 COLD 数据集的 37,480 条中文评论训练冒犯内容识别模型，研究人手有限时先复查哪些评论、怎样防止改写绕过，以及大模型复查有没有帮助。离线研究，没有上线。评论原文不在本仓库。

| 测试集 5,323 条 | 结果 |
|---|---|
| 复查 10%，最拿不准的优先 | 每万条漏放 280 条 |
| 复查 10%，风险最高的优先 | 每万条漏放 466 条 |
| 改写后的绕过率 | 34.8% 降到 6.9% |
| 反对歧视的评论被误判 | 62.1%，仍待解决 |

完整说明见 [研究报告](docs/研究报告.md) 和 [实验协议](docs/实验协议.md)。

## 运行

```
pip install -r requirements.txt
python run_all.py                           # 早期模型和改写测试评论，用作对照
python src/content_review/run.py            # 核对数据，冻结复查名单
python src/content_review/run.py --gpu      # 训练 RoBERTa，运行本地大模型
python src/content_review/run.py            # 校准、复查顺序、图表
python -m pytest -q tests/content_review
```

**数据**：从 <https://github.com/thu-coai/COLDataset> 下载，放到 `data/COLD/`。许可 Apache-2.0。训练需要显卡；大模型需要 Ollama 和 `qwen2.5:7b`。
