# 社区异常评论识别

项目网页：<https://bowang999.github.io/Bowang999/community-risk/>

用 YelpChi 的 45,954 条评论，检验评论之间的关系（同一用户、同一商家）能不能在同样的审核量下多找到异常评论。标签是 Yelp 的过滤结果，不等于确认造假。离线研究，没有上线。

## 主要结果

AP 是平均精确率，越高越好。下表是 3 个随机种子合起来、5 次切分的平均。

| 模型 | 换一批用户 | 全是新用户 | 换一批商家 |
|---|---|---|---|
| LightGBM，不看关系 | 0.890 | 0.890 | 0.782 |
| LightGBM，看关系 | 0.939 | 0.892 | 0.823 |
| 图网络，原始特征 | 0.938 | 0.899 | 0.851 |
| 图网络，与 LightGBM 同样特征 | 0.920 | 0.864 | 0.823 |
| **LightGBM 与图网络（原始特征）融合** | **0.952** | **0.915** | **0.864** |

- **最终方案是两者融合。** 三种设定、每次切分都比单用 LightGBM 高，95% 区间都不含 0。审核 10% 时，和不看关系相比，命中从 852 条升到 909 条，每千条送审的误报从 79 条降到 17 条。换成看不到关系的普通神经网络来融合，提升明显更少。这个检验是看到第二轮结果后追加的，规则写在计算之前，测试集以前看过。
- **要找出 90% 的异常，审核条数少约 25%。** 不看关系要审 1,823 条，融合要审 1,371 条，5 次切分都更少，95% 区间 22% 到 27%。其中大部分来自关系，融合比只用看关系的 LightGBM 再少 6%。这是事后补算的离线结果，没有测过审核时间。
- **换一份全新数据（Amazon），方向一致，但分不出。** 规则事先写定，只跑一次。融合平均仍最高（0.938 → 0.942，只看训练用户时 0.934 → 0.940），但 5 次切分里有 1 次更低，没有达到事先定的标准。
- **关系有用。** 只用 LightGBM，AP 也从 0.890 升到 0.939。只审 1% 时没有提升，不看关系已经基本抓满。
- **事先定好的主比较，图网络没有赢。** 给两类模型同样的特征，图网络在前两种设定下更差，换商家时分不出高低。
- **只用原始特征的图网络，要三个模型合起来才追得上。** 单个模型在前两种设定下 15 次全部低于 LightGBM。换商家时的优势从 0.001 到 0.091，不稳定。
- **新用户要去掉“同一用户”的关系。** 保留它，AP 会掉到 0.718，比不看关系的 0.890 更低。

六类模型各随机搜索 40 组参数，规则写在正式结果之前。完整说明见 [研究报告](docs/研究报告.md)、[第二轮实验协议](docs/第二轮实验协议.md) 、[补充检查规则](docs/第二轮补充检查_规则.md)、[融合检验规则](docs/第二轮融合检验_规则.md) 和 [Amazon 验证规则](docs/第三轮_Amazon验证_规则.md)。

## 运行

```
pip install -r requirements.txt
python -m pytest -q tests/community_risk

# 第二轮：调参和最终评估，结果写到 results/community_risk/c2，中断后会接着跑
python src/community_risk/c08_tune.py configs/community_risk/round2.json
python src/community_risk/c08_tune.py configs/community_risk/round2_smoke.json   # 小样本试跑，只查环境

# 补充检查：换掉邻居内容、逐类去掉关系、新用户
python src/community_risk/c09_recheck.py

# 融合检验：要先跑完 c08，用它存下的预测缓存
python src/community_risk/c10_fusion.py

# 审核量测算：找出 80%、90%、95% 的异常要审多少条，同样用 c08 的缓存
python src/community_risk/c12_workload.py

# Amazon 验证：第一次运行会自动下载数据，约 1.5 小时
python src/community_risk/c11_amazon.py

# 第一轮
python src/community_risk/run.py
```

第二轮在一台 RTX 5060 笔记本上约 28 小时，峰值内存 2.2 GB。仓库里已有调参记录，直接运行会跳过调参；想从零重跑，复制一份配置并换掉 `run_id`。

**数据**：从 <https://github.com/YingtongDou/CARE-GNN/tree/master/data> 下载 `YelpChi.zip`，解压到 `data/YelpChi/YelpChi.mat`。数据不包含在本仓库。

## 结果文件

- `results/community_risk/c2/`：第二轮，以这里为准。`08_compare.csv` 里的“可靠更好”只表示合起来后 5 次切分方向一致，要和单个模型的结果一起看。
- `results/community_risk/c3_amazon/`：Amazon 数据上的验证。
- `results/community_risk/c1/`：第一轮，只作对照。当时图网络没有认真调参。
