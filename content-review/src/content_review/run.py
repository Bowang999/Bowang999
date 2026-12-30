# -*- coding: utf-8 -*-
"""内容审核模块独立入口（不改旧的 run_all.py）。
python src/content_review/run.py            CPU 部分：核对→鲁棒性→校准→分流→图表（约 3 分钟）
python src/content_review/run.py --gpu      显卡部分：RoBERTa 2×2 + 本地 Qwen + 汇总（可断点续跑）
python src/content_review/run.py --only t04 只跑一步"""
import argparse, os, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; ap = argparse.ArgumentParser(); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--only", default=""); a = ap.parse_args()
S = [("t06_bert", ["--variant", v]) for v in ("raw", "norm", "aug", "both")] + [("t05_llm", []), ("t07_gpu_eval", [])] if a.gpu else [(s, []) for s in ("t01_audit", "t02_robust", "t03_calib", "t04_triage", "t09_figures")]
L = R / "logs/content_review"; L.mkdir(parents=True, exist_ok=True); env = {**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}; bad = []
for s, x in S:
    if a.only and not s.startswith(a.only): continue
    print("==", s, *x, flush=True)
    with open(L / f"{s}{'_' + x[1] if x else ''}.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", f"src/content_review/{s}.py", *x], cwd=R, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for l in p.stdout: print(l, end="", flush=True); f.write(l)
    if p.wait():
        bad.append(s)
        if not a.gpu: sys.exit(f"{s} 失败，见 {L}")
print("全部完成" if not bad else f"未完成：{bad}，修好后重跑本命令会自动续跑")
