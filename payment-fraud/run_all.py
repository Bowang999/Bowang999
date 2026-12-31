# -*- coding: utf-8 -*-
"""支付反欺诈：一条命令跑完。

  python run_all.py --fraud --smoke          # 小样本，检查能不能跑通，不写进正式结果
  python run_all.py                          # 全部步骤（第 4-13 步）
  python run_all.py --only 4 5               # 只跑早期版本，用作对照
  python run_all.py --fraud                  # 只跑第 6-13 步
  python run_all.py --data 数据文件夹 --out 新结果文件夹     # 指定位置；不想覆盖 results/ 时用 --out

第 14、15 步是补充检验，默认不跑，要用 --only 14 15，做法见 README。
第 12 步有显卡会快很多，没有也能跑。已有的模型缓存会直接使用；想从头训练，把 cache 文件夹改名。
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--only", nargs="*", type=int, default=None, help="只跑这些步骤")
ap.add_argument("--fraud", action="store_true", help="只跑第 6-13 步")
ap.add_argument("--smoke", action="store_true", help="第 6-13 步用 6 万笔小样本")
ap.add_argument("--data", help="放 train_transaction.csv 和 train_identity.csv 的文件夹")
ap.add_argument("--cache", help="缓存和模型放哪里")
ap.add_argument("--out", help="结果放哪里，默认 results/")
a = ap.parse_args()
for k, v in (("FRAUD_DATA_DIR", a.data), ("FRAUD_CACHE_DIR", a.cache), ("FRAUD_RESULTS_DIR", a.out)):
    if v:
        os.environ[k] = str(Path(v).expanduser().resolve())
if a.only is None:
    a.only = list(range(6 if a.fraud else 4, 14))
if a.smoke and min(a.only) < 6:
    sys.exit("--smoke 只用于第 6-13 步，请配合 --fraud 使用")

if a.smoke and max(a.only) > 13:
    sys.exit("第 14、15 步没有小样本模式")

sys.path.insert(0, str(SRC))
from config import RESULTS, find_csv  # noqa: E402

try:
    print("数据：", find_csv("train_transaction.csv").parent)
    find_csv("train_identity.csv")
except FileNotFoundError as e:
    sys.exit(str(e))

STEPS = [
    (4, "早期版本：LightGBM", "s04_fraud_lgb.py"),
    (5, "早期版本：三档分流", "s05_decision.py"),
    (6, "数据检查，复核早期版本", "s06_fraud_audit.py"),
    (7, "严格历史特征，LightGBM、GRU、Transformer 对比", "s07_fraud_models.py"),
    (8, "概率校准与成本决策", "s08_fraud_decision.py"),
    (9, "逐笔回放与延迟", "s09_fraud_replay.py"),
    (10, "画图", "s10_fraud_figures.py"),
    (11, "代理用户拼错的影响", "s11_fraud_uid_quality.py"),
    (12, "调参与多个随机种子", "s12_fraud_gpu_seeds.py"),
    (13, "5 个种子各算一遍成本决策", "s13_fraud_policy_seeds.py"),
    (14, "补充检验：答案晚到 30 天（先锁定，只算一次）", "s14_label_delay.py"),
    (15, "补充检验：以前没有欺诈记录的用户（先锁定，只算一次）", "s15_new_fraudsters.py"),
]
if {4, 5} & set(a.only):
    import shutil
    old = [RESULTS / f for f in ("s04_fraud.json", "probs_fraud.npz", "s05_decision.json") if (RESULTS / f).exists()]
    if old:
        snap = RESULTS / "_baseline_snapshots" / time.strftime("%Y%m%d_%H%M%S")
        snap.mkdir(parents=True)
        for f in old:
            shutil.copy2(f, snap / f.name)
        print("旧结果已备份到", snap)

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", FRAUD_SMOKE="1" if a.smoke else "0")
LOG = ROOT / "logs" / ("smoke.log" if a.smoke else "full.log")
LOG.parent.mkdir(exist_ok=True)
with open(LOG, "a", encoding="utf-8") as log:
    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
    say(f"\n===== 运行开始 {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    for num, name, script in STEPS:
        if num not in a.only:
            continue
        say(f"\n########## 第 {num} 步：{name} ##########")
        t0 = time.time()
        p = subprocess.Popen([sys.executable, "-u", script], cwd=SRC, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        p.wait()
        say(f"---- 第 {num} 步结束，返回码 {p.returncode}，用时 {(time.time() - t0) / 60:.1f} 分钟")
        if p.returncode:
            sys.exit(f"第 {num} 步出错，已停止。日志： {LOG}")
print(f"\n全部结束。日志： {LOG}")
