# -*- coding: utf-8 -*-
"""图文实验入口：python src/content_review/run_multimodal.py （可断点续跑：已算好的图片、向量、模型会跳过）"""
import os, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R / "data/multimodal/ToxiCN_MM"; L = R / "logs/content_review"; L.mkdir(parents=True, exist_ok=True); env = {**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}
z = D / "raw/meme.zip"; mark = D / "images/_解压完成"
if not mark.exists():
    if not z.exists(): sys.exit(f"没找到 {z}")
    (D / "images").mkdir(parents=True, exist_ok=True); print("解压中，约几分钟…", flush=True)
    pw = os.environ.get("TOXICN_KEY") or (D / "raw/key.txt").read_text(encoding="utf-8").strip(); r = subprocess.run(["tar", "-xf", str(z), "-C", str(D / "images"), "--passphrase", pw])
    if r.returncode or len(list((D / "images").rglob("*.jpg"))) < 12000:
        print("系统 tar 解不开，改用 pyzipper…", flush=True); subprocess.run([sys.executable, "-m", "pip", "install", "pyzipper", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"], check=True); import pyzipper
        with pyzipper.AESZipFile(z) as f: f.extractall(D / "images", pwd=pw.encode())
    mark.write_text("ok")
for s in ("m1_prepare", "m2_features", "m3_eval"):
    print("==", s, flush=True)
    with open(L / f"{s}.log", "w", encoding="utf-8", buffering=1) as f:
        p = subprocess.Popen([sys.executable, "-u", f"src/content_review/{s}.py"], cwd=R, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for l in p.stdout: print(l, end="", flush=True); f.write(l)
    if p.wait(): sys.exit(f"{s} 失败，日志在 {L}")
print("图文实验全部完成")
