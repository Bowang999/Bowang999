# -*- coding: utf-8 -*-
"""社区异常评论模块独立入口。 python src/community_risk/run.py ；--from c04 续跑"""
import argparse, os, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="s", default="c01"); ap.add_argument("--config", default="configs/community_risk/main.json"); a = ap.parse_args(); L = R / "logs/community_risk"; L.mkdir(parents=True, exist_ok=True)
for s in ("c01_audit", "c02_tabular", "c02b_stress", "c03_gnn", "c04_compare", "c06_figures"):
    if s.split("_")[0] < a.s: continue
    print("==", s, flush=True)
    with open(L / f"{s}.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", f"src/community_risk/{s}.py", a.config], cwd=R, env={**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for l in p.stdout: print(l, end="", flush=True); f.write(l)
    if p.wait(): sys.exit(f"{s} 失败，见 {L}；修好后用 --from {s[:3]} 续跑")
print("全部完成")
