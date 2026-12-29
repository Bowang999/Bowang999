# 数据下载说明

来源：Kaggle 数据集 "All Lending Club loan data"（作者 wordsforthewise），需要登录 Kaggle 账号。
网址：https://www.kaggle.com/datasets/wordsforthewise/lending-club

点页面右上角 Download，会得到一个压缩包（体积较大，建议在网络好的时候下）。解压后把下面两个文件放进本文件夹（`data/raw/`）：

| 文件 | 内容 | 解压后大小 |
|---|---|---|
| `accepted_2007_to_2018Q4.csv`（或 `.csv.gz`） | 获批并放款的贷款，约 226 万笔、151 列 | 约 1.6 GB |
| `rejected_2007_to_2018Q4.csv`（或 `.csv.gz`） | 被拒绝的申请，两千多万条、9 列 | 约 1.7 GB |

压缩的 `.gz` 和解压后的 `.csv` 都可以，不用改文件名。放好后运行 `python run_all.py`。
