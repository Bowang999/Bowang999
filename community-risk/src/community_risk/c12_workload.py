# -*- coding: utf-8 -*-
"""审核量测算：要找出一定比例的异常评论，按模型排序从头往下审，得审多少条。
只读 c08 存下的分数，不训练。2027-01-02 事后补算，只做用户隔离这一种设定；融合办法与 c10_fusion.py 相同。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cm_lib import *

O, L, G, F = "LGB单条", "LGB关系", "图网络(原始特征)", "融合 LGB+图网络"; W = np.linspace(0, 1, 21); Q = (.5, .8, .9, .95); NB = 1000
P = ROOT / "cache/community_risk/c2/pred"; OUT = ROOT / "results/community_risk/c2"


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fuse(a, b, y, dv):
    z = lambda v: (v - v[dv].mean()) / v[dv].std(); a, b = z(a), z(b); w = W[int(np.argmax([AP(y[dv], ((1 - t) * a + t * b)[dv]) for t in W]))]; return (1 - w) * a + w * b


def need(y, s):
    """每个召回目标要审的条数。"""
    c = np.cumsum(y[np.argsort(-s, kind="stable")]); return np.array([np.searchsorted(c, np.ceil(q * y.sum())) + 1 for q in Q], float)


X, y, A, _ = load(); u, _e = users(A["rur"]); rows, N, B, one = [], [], [], []
for sd in range(5):
    p = split(y, [.6, .2, .2], sd, u); dv, te = p == 1, p == 2; yt = y[te]
    S = {f: [logit(np.load(P / f"用户_{sd}_{f}_{k}.npy").astype(float)) for k in (1, 2, 3)] for f in (O, L, G)}; E = {f: np.mean(v, 0) for f, v in S.items()}; E[F] = fuse(E[L], E[G], y, dv); T = {f: E[f][te] for f in (O, L, F)}
    n = {f: need(yt, s) for f, s in T.items()}; N.append([n[f] for f in T]); k = int(round(.1 * len(yt)))
    for f, s in T.items(): rows.append({"设定": "用户隔离", "切分": sd, "模型": f, "测试条数": len(yt), "异常条数": int(yt.sum()), "审10%条数": k, "审10%命中": int(yt[np.argsort(-s, kind="stable")[:k]].sum()), **{f"找出{q:.0%}要审": int(v) for q, v in zip(Q, n[f])}})
    one.append([1 - need(yt, fuse(S[L][k][:], S[G][k], y, dv)[te]) / need(yt, S[O][k][te]) for k in range(3)])
    g = np.unique(u[te], return_inverse=True)[1]; ix = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1]); r = np.random.default_rng(sd); b = []
    for _b in range(NB): j = np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]); b.append([need(yt[j], s[j]) for s in T.values()])
    B.append(b); print("切分", sd, flush=True)
N, B, one = np.array(N), np.array(B), np.array(one); cut = lambda m, i: 1 - m[..., 2, :] / m[..., i, :]; comp = []
for i, name in ((0, O), (1, L)):
    d, b = 1 - N.mean(0)[2] / N.mean(0)[i], 1 - B.mean(0)[:, 2] / B.mean(0)[:, i]
    for q, t in enumerate(Q): comp.append({"对照": name, "找出异常": f"{t:.0%}", "对照要审": N.mean(0)[i, q], "融合要审": N.mean(0)[2, q], "少审比例": d[q], "95%下": np.quantile(b[:, q], .025), "95%上": np.quantile(b[:, q], .975), "更少的切分数": int((cut(N, i)[:, q] > 0).sum()), "单个模型15次更少": int((one[..., q] > 0).sum()) if i == 0 else ""})
pd.DataFrame(rows).to_csv(OUT / "12_workload.csv", index=False, encoding="utf-8-sig"); C = pd.DataFrame(comp); C.to_csv(OUT / "12_workload_compare.csv", index=False, encoding="utf-8-sig"); print(C.round(4).to_string())
