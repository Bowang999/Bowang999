# -*- coding: utf-8 -*-
"""公共部分：路径、配置、运行编号、资源记录。所有产物都写到 run_id 子目录，不覆盖其他运行。"""
import argparse, json, os, platform, random, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def parse(desc=""):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/main.json")
    return ap.parse_known_args()[0]


class Ctx:
    def __init__(self, config="configs/main.json"):
        self.cfg = json.loads((ROOT / config).read_text(encoding="utf-8"))
        self.run = self.cfg["run_id"]
        self.raw = ROOT / "data" / "raw"
        self.cache = ROOT / "cache" / self.run
        self.res = ROOT / "results" / self.run
        for p in (self.cache, self.res, ROOT / "logs"):
            p.mkdir(parents=True, exist_ok=True)
        random.seed(self.cfg["seed"]); np.random.seed(self.cfg["seed"])

    def save(self, name, obj):
        (self.res / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_np), encoding="utf-8")

    def load(self, name):
        return json.loads((self.res / name).read_text(encoding="utf-8"))

    def csv(self, name, rows):
        import pandas as pd
        df = rows if hasattr(rows, "to_csv") else pd.DataFrame(rows)
        df.to_csv(self.res / name, index=False, encoding="utf-8-sig")
        return df


def _np(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


class Step:
    """记录每步的耗时和峰值内存，追加到 results/<run>/runtime.csv。"""
    def __init__(self, ctx, name): self.ctx, self.name = ctx, name
    def __enter__(self):
        self.t = time.time(); print(f"[{self.name}] 开始", flush=True); return self
    def __exit__(self, et, ev, tb):
        sec = round(time.time() - self.t, 1)
        try:
            import psutil
            mi = psutil.Process().memory_info()
            peak = getattr(mi, "peak_wset", None)
            if peak is None:
                import resource; peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            gb = round(peak / 1e9, 2)
        except Exception:
            gb = ""
        f = self.ctx.res / "runtime.csv"
        new = not f.exists()
        with open(f, "a", encoding="utf-8") as w:
            if new: w.write("步骤,秒,峰值内存GB,状态,设备\n")
            w.write(f"{self.name},{sec},{gb},{'失败' if et else '完成'},{platform.system()} {os.cpu_count()}核\n")
        print(f"[{self.name}] {'失败' if et else '完成'} {sec}s 峰值内存 {gb}GB", flush=True)
