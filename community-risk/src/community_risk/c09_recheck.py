# -*- coding: utf-8 -*-
"""第二轮补充检查：用调好的 LightGBM 重验“打乱邻居”和“新用户保留同用户关系”。规则见 第二轮补充检查_规则.md"""
import sys, json, time, os
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cm_lib import *
from sklearn.metrics import average_precision_score as AP
R2 = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/community_risk/c2"); PF = R2 / "09_pred"; PF.mkdir(parents=True, exist_ok=True); al = ("rur", "rsr", "rtr")


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit(F_, y, p, hp, seed):   # 与 c08_tune.fit_lgb 相同
    b = {"objective": "binary", "metric": "average_precision", "verbose": -1, "num_threads": 0, "seed": seed, **hp}; q = {"max_bin": b.pop("max_bin")}; d = lgb.Dataset(F_[p == 0], y[p == 0], params=q); v = lgb.Dataset(F_[p == 1], y[p == 1], reference=d, params=q); return lgb.train(b, d, 20000, [v], callbacks=[lgb.early_stopping(100, verbose=False)]).predict(F_)


X, y, A, _ = load(); u, _e = users(A["rur"]); hp = json.loads((R2 / "08_chosen.json").read_text(encoding="utf-8"))["LGB关系"]["超参数"]
def feat(k, G, sd):
    kw = {"完整": {}, "打乱邻居内容": {"shuffle": 1000 + sd}, "只看数量": {"attr": False}, "去掉同用户": {"which": ("rsr", "rtr")}, "去掉同星级": {"which": ("rur", "rtr")}, "去掉同月": {"which": ("rur", "rsr")}, "保留同用户": {}}[k]; return np.hstack([X, rel_features(X, G, **kw)[0]])
JOB = [("用户隔离", "完整", 0, 1)] + [(m, k, sd, s) for s in (1, 2, 3) for m, k in (("用户隔离", "打乱邻居内容"), ("严格", "保留同用户"), ("用户隔离", "只看数量"), ("用户隔离", "去掉同用户"), ("用户隔离", "去掉同星级"), ("用户隔离", "去掉同月")) for sd in range(5)]
t0 = time.time()
for m, k, sd, s in JOB:
    f = PF / f"{m}_{k}_{sd}_{s}.npy"
    if f.exists(): continue
    p = split(y, [.6, .2, .2], sd, u); G = {r: restrict(A[r], p == 0) for r in al} if m == "严格" else A; q = fit(feat(k, G, sd), y, p, hp, s); np.save(f, q.astype(np.float32)); print(m, k, sd, s, round(AP(y[p == 2], q[p == 2]), 4), f"{time.time()-t0:.0f}s", flush=True)
rows = []
for m, k in dict.fromkeys((a, b) for a, b, *_ in JOB[1:]):
    for sd in range(5):
        te = split(y, [.6, .2, .2], sd, u) == 2; e = np.mean([logit(np.load(PF / f"{m}_{k}_{sd}_{s}.npy")) for s in (1, 2, 3)], 0); rows.append({"设定": m, "做法": k, "切分": sd, **full(y[te], e[te], [.01, .05, .1])})
T = pd.DataFrame(rows); T.to_csv(R2 / "09_recheck.csv", index=False, encoding="utf-8-sig"); print(T.pivot_table(index=["设定", "做法"], columns="切分", values="AP").assign(均值=lambda d: d.mean(axis=1)).round(4).to_string()); print("完成")
