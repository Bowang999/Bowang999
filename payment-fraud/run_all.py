# -*- coding: utf-8 -*-
"""支付反欺诈。

  python run_all.py --only 4 5        # 早期版本，第 6 步会用它做对照
  python run_all.py --fraud --smoke   # 小样本端到端测试
  python run_all.py --fraud           # 第 6-10 步完整实验
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
LOG = ROOT / "results" / "run_log.txt"

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", type=int, default=None)
ap.add_argument("--max_train", type=int, default=0)
ap.add_argument("--llm", default="qwen2.5:7b")
ap.add_argument("--fraud", action="store_true", help="只跑第 6-10 步")
ap.add_argument("--smoke", action="store_true", help="第 6-10 步用小样本")
a = ap.parse_args()
if a.fraud and a.only is None:
    a.only = [6, 7, 8, 9, 10]
if a.smoke and (a.only is None or min(a.only) < 6):
    sys.exit("--smoke 只用于第 6-10 步，请配合 --fraud 使用")

if a.only and min(a.only) >= 6:
    LOG = ROOT / "logs" / ("fraud_v2_smoke.log" if a.smoke else "fraud_v2.log")      # 新步骤不写进旧日志

mt = ["--max_train", str(a.max_train)] if a.max_train else []
STEPS = [
    (4, "交易/账号层反欺诈 LightGBM", ["s04_fraud_lgb.py"]),
    (5, "决策层三档分流", ["s05_decision.py"]),
    (6, "反欺诈升级：旧版复核与数据审计", ["s06_fraud_audit.py"]),
    (7, "反欺诈升级：严格历史特征、GRU、Transformer 消融", ["s07_fraud_models.py"]),
    (8, "反欺诈升级：校准与成本决策", ["s08_fraud_decision.py"]),
    (9, "反欺诈升级：逐笔回放一致性与延迟", ["s09_fraud_replay.py"]),
    (10, "反欺诈升级：图", ["s10_fraud_figures.py"]),
]
if any((a.only is None or n in a.only) for n in (4, 5)):
    import shutil
    old = [ROOT / "results" / f for f in ("s04_fraud.json", "probs_fraud.npz", "s05_decision.json")]
    snap = ROOT / "results" / "_baseline_snapshots" / time.strftime("%Y%m%d_%H%M%S")
    if any(f.exists() for f in old):
        snap.mkdir(parents=True)
        for f in old:
            if f.exists():
                shutil.copy2(f, snap / f.name)
        print("旧结果已备份到", snap)

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
if a.smoke:
    env["FRAUD_SMOKE"] = "1"
env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
LOG.parent.mkdir(exist_ok=True)
with open(LOG, "a", encoding="utf-8") as log:
    log.write(f"\n===== 运行开始 {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    for num, name, cmd in STEPS:
        if a.only and num not in a.only:
            continue
        head = f"\n########## 第 {num} 步：{name} ##########"
        print(head)
        log.write(head + "\n")
        t0 = time.time()
        p = subprocess.Popen([sys.executable, "-u"] + cmd, cwd=SRC, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        p.wait()
        tail = f"---- 第 {num} 步结束，返回码 {p.returncode}，用时 {(time.time()-t0)/60:.1f} 分钟"
        print(tail)
        log.write(tail + "\n")
        if p.returncode != 0 and num in (1,):
            print("第 1 步失败，后续步骤依赖它，停止。请查看 results/run_log.txt。")
            break
print(f"\n全部结束。日志: {LOG}")
