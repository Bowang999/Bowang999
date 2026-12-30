# 短视频个性化推荐（KuaiRand-1K 离线实验）

项目网页：<https://bowang999.github.io/Bowang999/short-video-recommendation/>

基于快手公开的真实曝光日志，做一套“召回 → 排序 → 重排”的离线推荐实验。**全部是离线结果，没有上线，没有 A/B。**

回答三个问题：

| 问题 | 结论（测试期 2022-04-29 至 05-08） |
|---|---|
| 个性化召回比热门榜多找回多少？ | 单路个性化都输给“昨日热门”；多路融合 Recall@100 为 1.31%，热门为 1.12%，多命中 1,440 个（+11%） |
| 用户历史对排序有没有增量？ | 手工的“用户×作者/标签”偏好有用（GAUC +0.021）；在此之上再加行为序列，均值池化和 DIN 都没有可靠增量 |
| 多样性要牺牲多少相关性？ | 同作者最多 1 条：作者数从 9.41 升到 10，NDCG@10 从 5.91% 降到 5.82% |

额外发现：用曝光日志训练的排序模型直接给召回候选排序，会比召回原序更差（NDCG@10 2.07% 对 3.75%）；改用召回候选训练后升到 5.91%。

## 复跑（Windows PowerShell）

```powershell
conda create -n rec python=3.11 -y; conda activate rec
pip install -r requirements.txt
# 可选：pip install faiss-cpu

# 数据：从 https://zenodo.org/records/10439422 下载 KuaiRand-1K.tar.gz（1.1 GB）放到 data\raw\
# MD5 应为 6b0b9c8222d67fcd4c676218edca3f1f
tar -xzf data\raw\KuaiRand-1K.tar.gz -C data\raw --exclude "*statistic*"

python -m pytest -q tests          # 单元测试
python run_all.py --smoke          # 人造小样本贯通，约 1 分钟，不是实验结果
python run_all.py                  # 正式实验，一条命令从数据到图表
python run_all.py --from 4         # 从第 4 步续跑
python src\demo.py --user 728 --day 25    # 看一个用户的推荐列表
python src\demo.py --user new --day 25    # 新用户
python src\demo.py --case fail --day 25   # 零命中案例
```

演示需要先跑过 `python src\s01_data.py`（约 1 分钟）；第 25 天的候选和重排模型已放在 `cache/r1_1k/`，其他日期要先跑完第 2 步。

每步耗时和峰值内存见 `results/r1_1k/runtime.csv`。最大内存约 5 GB。**本次在 2 核、7.7 GB 内存的 Linux 云端环境实跑，Windows 原生环境还没有复跑。**

## 目录

```
configs/main.json        全部参数
src/s01_data.py          校验、读取、审计、时间切分
src/features.py          历史快照特征（只看前一天及以前）
src/recall.py tower.py   热门、ItemCF、作者、双塔、融合
src/s02_recall.py        召回调参与测试
src/s03_rank.py          曝光排序：LR、LightGBM、均值池化、DIN、随机曝光诊断
src/s03b_why_no_gain.py  补充：序列为什么没有增量
src/s04_rerank.py        端到端 Top 10 与多样性重排
src/s04b_candidate_ranker.py  第二轮：用召回候选训练重排模型
src/demo.py              单用户演示
results/r1_1k/           结果 CSV/JSON/图
docs/                    研究报告、实验协议、上线验证方案
```

数据：KuaiRand（Gao 等，CIKM 2022）。Zenodo 页面标 CC BY 4.0，GitHub 仓库标 CC BY-SA 4.0；使用时请同时查看两处。数据不随仓库分发。
