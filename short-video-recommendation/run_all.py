# -*- coding: utf-8 -*-
"""一键复跑。 python run_all.py            正式配置
              python run_all.py --smoke    用脚本生成的小样本贯通全流程（不是实验结果）
              python run_all.py --from 3   从第 3 步续跑"""
import argparse, os, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--from", dest="start", type=int, default=1); ap.add_argument("--to", type=int, default=7); a = ap.parse_args()
cfg = "configs/smoke.json" if a.smoke else "configs/main.json"; env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}; (R / "logs").mkdir(exist_ok=True)
if a.smoke: subprocess.run([sys.executable, "tests/make_smoke.py"], cwd=R, env=env, check=True)
steps = ["src/s01_data.py", "src/s02_recall.py", "src/s03_rank.py", "src/s04_rerank.py", "src/s04b_candidate_ranker.py", "src/s05_report.py", "src/s03b_why_no_gain.py"]
for i, s in enumerate(steps, 1):
    if not a.start <= i <= a.to: continue
    log = R / "logs" / f"{'smoke_' if a.smoke else ''}{Path(s).stem}.log"
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", s, "--config", cfg], cwd=R, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for line in p.stdout: print(line, end=""); f.write(line)
    if p.wait(): sys.exit(f"第 {i} 步失败，日志 {log}；修好后用 --from {i} 续跑")
