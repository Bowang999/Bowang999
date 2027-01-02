# -*- coding: utf-8 -*-
"""第二轮融合检验：LightGBM 加关系 + 图网络(原始特征)。只读 c08 存下的分数，不训练。规则见 第二轮融合检验_规则.md"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cm_lib import *

L, G, M = "LGB关系", "图网络(原始特征)", "MLP单条"; W = np.linspace(0, 1, 21); NB = 1000
P = ROOT / "cache/community_risk/c2/pred"; OUT = ROOT / "results/community_risk/c2"


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fuse(a, b, y, dv):
    z = lambda v: (v - v[dv].mean()) / v[dv].std(); a, b = z(a), z(b); w = W[int(np.argmax([AP(y[dv], ((1 - t) * a + t * b)[dv]) for t in W]))]; return (1 - w) * a + w * b, float(w)


X, y, A, _ = load(); u, _e = users(A["rur"]); prod = connected_components(A["rsr"] + A["rtr"], directed=False)[1]
rows, comp, boots = [], [], {}
for mode in ("用户隔离", "严格(去掉同用户边)", "商家隔离"):
    grp = prod if mode == "商家隔离" else u; D = {}; BS = {}; one = {k: [] for k in (1, 2, 3)}
    for sd in range(5):
        p = split(y, [.6, .2, .2], sd, grp); dv, te = p == 1, p == 2; yt = y[te]; S = {f: [logit(np.load(P / f"{mode[:2]}_{sd}_{f}_{k}.npy").astype(float)) for k in (1, 2, 3)] for f in (L, G, M)}; E = {f: np.mean(v, 0) for f, v in S.items()}
        E["融合 LGB+图网络"], w1 = fuse(E[L], E[G], y, dv); E["融合 LGB+MLP单条"], w2 = fuse(E[L], E[M], y, dv)
        for f, s in E.items(): rows.append({"设定": mode, "切分": sd, "模型": f, "第二个模型权重": {"融合 LGB+图网络": w1, "融合 LGB+MLP单条": w2}.get(f), **full(yt, s[te], [.01, .05, .1])})
        for k in (1, 2, 3): f1, _w = fuse(S[L][k - 1], S[G][k - 1], y, dv); one[k].append(AP(yt, f1[te]) - AP(yt, S[L][k - 1][te]))
        g = np.unique(grp[te], return_inverse=True)[1]; ix = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1]); r = np.random.default_rng(sd); T = {f: s[te] for f, s in E.items()}; B = []
        for _b in range(NB): j = np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]); B.append([AP(yt[j], T[f][j]) for f in E])
        BS[sd] = np.array(B); D[sd] = [AP(yt, T[f]) for f in E]; names = list(E)
    D, B = np.array([D[s] for s in range(5)]), np.mean([BS[s] for s in range(5)], 0)
    for b in (L, G, "融合 LGB+MLP单条"):
        i, j = names.index("融合 LGB+图网络"), names.index(b); d = D[:, i] - D[:, j]; lo, hi = np.quantile(B[:, i] - B[:, j], [.025, .975]); sg = [float(np.mean(one[k])) for k in one] if b == L else None
        comp.append({"设定": mode, "对照": b, "AP差均值": d.mean(), "95%下": lo, "95%上": hi, "最小": d.min(), "最大": d.max(), "更好的切分数": int((d > 0).sum()), "单种子差(1/2/3)": "" if sg is None else " / ".join(f"{v:+.4f}" for v in sg), "单种子15次更高": "" if sg is None else int(sum(v > 0 for k in one for v in one[k]))
            , "结论": "可靠更好" if d.min() > 0 and lo > 0 and (sg is None or min(sg) > 0) else "可靠更差" if d.max() < 0 and hi < 0 else "分不出"})
    print(mode, "完成", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "10_fusion.csv", index=False, encoding="utf-8-sig"); C = pd.DataFrame(comp); C.to_csv(OUT / "10_fusion_compare.csv", index=False, encoding="utf-8-sig")
print(R.groupby(["设定", "模型"], sort=False)[[c for c in R.columns if c in ("AP", "第二个模型权重") or "10%" in c]].mean().round(4).to_string()); print(C.round(4).to_string())
