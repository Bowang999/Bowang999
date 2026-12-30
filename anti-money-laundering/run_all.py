# -*- coding: utf-8 -*-
"""统一入口。
  python run_all.py --smoke     微型合成数据跑通全流程（明确标记 demo，不是 IBM 结果），约 2 分钟
  python run_all.py --full      HI-Small 正式实验（4 核 CPU 约 1 小时，可中断续跑）
  python run_all.py --li        LI-Small 低阳性率稳健性实验
  python run_all.py --llm       冻结案件上跑本地大模型（需要本机 Ollama）
  python run_all.py --only gnn --full     只跑某一步：data features tabular gnn evaluate agent figures
已完成的步骤会读缓存（work/）；想重算，把对应缓存改名即可。"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("data", ["data.py"]), ("features", ["features.py"]), ("tabular", ["tabular.py"]), ("gnn", ["gnn.py"]), ("evaluate", ["evaluate.py"]), ("agent", ["agent.py", "--mode", "template"]), ("agent_masked", ["agent.py", "--mode", "template", "--mask"]), ("figures", ["figures.py"])]
ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
for f in ("smoke", "full", "li", "llm"):
    g.add_argument("--" + f, action="store_true")
ap.add_argument("--only")
a = ap.parse_args()
cfg = "configs/demo.json" if a.smoke else "configs/li_small.json" if a.li else "configs/default.json"
steps = [("agent_llm", ["agent.py", "--mode", "llm"]), ("figures", ["figures.py"])] if a.llm else STEPS
if a.li:
    steps = [(n, c + (["1e9", "M_mlp", "D_sage"] if n == "gnn" else [])) for n, c in STEPS if not n.startswith("agent")]
if a.only:
    steps = [s for s in steps if s[0] == a.only] or sys.exit(f"没有步骤 {a.only}")
env = dict(os.environ, AML_CONFIG=cfg, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
(ROOT / "logs").mkdir(exist_ok=True)
for n, c in steps:
    t = time.time()
    print(f"== {n}  [{cfg}]", flush=True)
    log = ROOT / "logs" / f"{Path(cfg).stem}_{n}.log"
    with open(log, "a", encoding="utf-8") as L:
        L.write(f"=== START {time.strftime('%Y-%m-%d %H:%M:%S')}\n"); L.flush()
        while True:                                            # 返回码 3 = 时间预算用完，续跑
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "src" / c[0])] + c[1:], cwd=ROOT, env=env, stdout=L, stderr=subprocess.STDOUT).returncode
            if r != 3:
                break
        L.write(f"=== END exit={r} seconds={time.time()-t:.0f}\n")
    if r:
        sys.exit(f"步骤 {n} 失败，见 {log}")
    print(f"   完成，{time.time()-t:.0f} 秒", flush=True)
print("结果在 results/，图在 figures/")
