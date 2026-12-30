# 点评平台异常评论识别

项目网页：<https://bowang999.github.io/Bowang999/community-risk/>

用 YelpChi 的 45,954 条评论，检验评论之间的关系能不能在同样的审核量下多找到可疑评论。标签是 Yelp 的过滤结果，不等于确认造假。离线研究，没有上线。

| 五次划分平均 | 只看单条评论 | 加入关系 |
|---|---|---|
| 平均精确率 | 0.852 | 0.923 |
| 审核 1% 的命中数 | 92 | 92 |
| 审核 10% 的命中数 | 831 | 887 |

完整说明见 [研究报告](docs/研究报告.md) 和 [实验协议](docs/实验协议.md)。

## 运行

```
pip install -r requirements.txt
python -m pytest -q tests/community_risk
python src/community_risk/run.py              # 从数据到图表
python src/community_risk/run.py --from c04   # 从某一步继续
```

**数据**：从 <https://github.com/YingtongDou/CARE-GNN/tree/master/data> 下载 `YelpChi.zip`，解压到 `data/YelpChi/YelpChi.mat`。数据不包含在本仓库。
