# -*- coding: utf-8 -*-
"""第二轮公共部分：逐组落盘的随机搜索、直到验证集不再提升才停的训练循环、峰值内存记录。"""
import json, time
import torch
from ct_lib import *

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Trials:
    def __init__(self, c, name): self.f = c.res / f"{name}.jsonl"; self.d = [json.loads(l) for l in self.f.open(encoding="utf-8")] if self.f.exists() else []
    def run(self, fam, n, sample, fn, key="验证AP"):
        for i in range(n):
            if any(d["类"] == fam and d["组"] == i for d in self.d): continue
            hp = sample(np.random.default_rng([i, sum(map(ord, fam))])); t = time.time()
            try: r = fn(hp)
            except RuntimeError as e:
                if "out of memory" not in str(e): raise
                torch.cuda.empty_cache(); r = {key: -1.0, "备注": "显存不足，跳过"}
            d = {"类": fam, "组": i, **r, "秒": round(time.time() - t, 1), "超参数": hp}; self.d.append(d)
            with self.f.open("a", encoding="utf-8") as w: w.write(json.dumps(d, ensure_ascii=False, default=float) + "\n")
            print(" ", fam, i, r, d["秒"], "s", flush=True)
        return max((d for d in self.d if d["类"] == fam), key=lambda d: d[key])["超参数"]
    def summary(self, key="验证AP"): return [{"类": f, "试验数": len(v), f"最好{key}": max(v), f"中位{key}": float(np.median(v))} for f in dict.fromkeys(d["类"] for d in self.d) for v in [[d[key] for d in self.d if d["类"] == f]]]


def loop(net, groups, step, valid, n, bs, seed, max_ep, sel=None):
    """step(下标)→损失；valid()→验证 AP。每半轮验证一次；2 次不升：回到最好参数、学习率×0.3；5 次不升：停。返回 (最好AP, 最佳轮, 是否碰到上限)。"""
    opt = torch.optim.AdamW(groups); base = [g["lr"] for g in opt.param_groups]; sc = torch.amp.GradScaler(DEV, enabled=DEV == "cuda"); r = np.random.default_rng(seed); st = (n + bs - 1) // bs; wm = max(1, int(.1 * st * 3)); f, k, bad = 1., 0, 0; best = (-1, None, 0); snap = lambda: {a: t.detach().cpu().clone() for a, t in net.state_dict().items()}
    for ep in range(max_ep):
        pm = r.permutation(n)
        for b in range(st):
            net.train()
            for g, l0 in zip(opt.param_groups, base): g["lr"] = l0 * f * min(1, (k + 1) / wm)
            with torch.autocast(DEV, enabled=DEV == "cuda"): l = step(pm[b * bs:(b + 1) * bs])
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); k += 1
            if k % max(1, st // 2) == 0:
                net.eval(); a = float(valid())
                if a > best[0]: best = (a, snap(), k / st); bad = 0
                else:
                    bad += 1
                    if bad % 2 == 0: f *= .3; net.load_state_dict(best[1])
                if bad >= 5: break
        if bad >= 5: break
    net.load_state_dict(best[1]); net.eval(); return best[0], best[2], int(bad < 5)


def finish(c, name, t0):
    import psutil; m = psutil.Process().memory_info(); p = getattr(m, "peak_wset", None)
    if p is None: import resource; p = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    f = c.res / "runtime.csv"; new = not f.exists(); g = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
    with open(f, "a", encoding="utf-8") as w: w.write(("步骤,秒,峰值内存GB,峰值显存GB,设备\n" if new else "") + f"{name},{time.time()-t0:.0f},{p/1e9:.2f},{g:.2f},{torch.cuda.get_device_name(0) if DEV == 'cuda' else platform.system()}\n")
