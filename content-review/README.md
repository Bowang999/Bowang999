# 多模态内容安全识别与智能审核

项目网页：<https://bowang999.github.io/Bowang999/content-review/>

用 37,480 条中文评论和 12,000 张中文表情包，研究三件事：怎样防止改写绕过审核，人手有限时先复查哪些，加上图片有没有帮助。离线研究，没有上线。评论原文和图片都不在本仓库。

## 主要结果

都是 3 个随机种子的平均。

| 问题 | 结果 |
|---|---|
| 加入改写样本训练，绕过率 | 35.1% → 7.4%，原文 F1 保持在 0.79 |
| 代价：改写过的正常评论被误伤 | 14.3% → 23.7%，原文误伤不变（22%） |
| 人审 10%，最拿不准的优先，对风险最高的优先 | 每万条漏放 518 → 276 条（假设人工全部判对） |
| 图文：分开训练再合并分数，对只看文字 | 误伤 10% 时，有害内容召回 63.7% → 70.4% |
| 图文：放进一个模型一起训练，对只看文字（事先定的主比较） | 分不出高低 |
| 反对歧视的评论被误判 | 61.9%，仍待解决 |

大模型复核、概率校准和自动处置是第一轮的结果，没有用新模型重做。完整说明见 [研究报告](docs/研究报告.md)；规则见 [实验协议](docs/实验协议.md)、[图文实验协议](docs/图文实验协议.md)、[第二轮实验协议](docs/第二轮实验协议.md)、[分流重算规则](docs/第二轮分流重算_规则.md)。

## 运行

```
pip install -r requirements.txt
python -m pytest -q tests/content_review

python run_all.py                                 # 早期模型和改写测试评论，用作对照

# 第一轮
python src/content_review/run.py                  # 核对数据，冻结复查名单
python src/content_review/run.py --gpu            # 训练 RoBERTa，运行本地大模型
python src/content_review/run.py                  # 校准、复查顺序、图表
python src/content_review/run_multimodal.py       # 图文，需要先申请数据

# 第二轮，需要显卡，中断后会接着跑
python src/content_review/t10_text2.py            # 文字：调参、四种方案，约 6.8 小时
python src/content_review/t11_triage2.py          # 复查顺序和误伤，约 1 分钟
python src/content_review/m4_end2end.py           # 图文，约 5 小时
```

第二轮要用到第一轮生成的分组文件，请先跑第一轮。时间在 RTX 5060 笔记本上测得。

## 数据

- **COLD**：从 <https://github.com/thu-coai/COLDataset> 下载，放到 `data/COLD/`。许可 Apache-2.0。
- **ToxiCN_MM 2.0**：需要向作者申请，许可 CC BY-NC-ND 4.0，仅限科研，图片不得再分发。见 [图文数据说明](docs/图文数据缺口.md)。
- 大模型部分需要 Ollama 和 `qwen2.5:7b`。

## 结果文件

- `results/content_review/t2/`、`m2/`：第二轮，文字和图文，以这里为准。
- `results/content_review/t1/`、`m1/`：第一轮。
