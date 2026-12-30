# -*- coding: utf-8 -*-
"""社区异常评论：数据、切分、关系特征、同预算指标。只依赖 numpy/scipy，不需要 DGL。"""
import json, os, platform, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]; REL = {"rur": "net_rur", "rsr": "net_rsr", "rtr": "net_rtr"}
CN = {"rur": "同用户", "rsr": "同商家同星级", "rtr": "同商家同月"}


class Ctx:
    def __init__(self, cfg="configs/community_risk/main.json"):
        self.cfg = json.loads((ROOT / cfg).read_text(encoding="utf-8")); r = self.cfg["run_id"]
        self.res, self.cache = ROOT / "results/community_risk" / r, ROOT / "cache/community_risk" / r
        for p in (self.res, self.cache, ROOT / "logs/community_risk"): p.mkdir(parents=True, exist_ok=True)

    def csv(self, name, rows):
        import pandas as pd
        d = rows if hasattr(rows, "to_csv") else pd.DataFrame(rows); d.to_csv(self.res / name, index=False, encoding="utf-8-sig"); return d

    def save(self, name, o): (self.res / name).write_text(json.dumps(o, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

    def time(self, name, t0):
        import psutil; f = self.res / "runtime.csv"; new = not f.exists(); mi = psutil.Process().memory_info(); pk = getattr(mi, "peak_wset", None)
        if pk is None:
            import resource; pk = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with open(f, "a", encoding="utf-8") as w:
            if new: w.write("步骤,秒,峰值内存GB,设备\n")
            w.write(f"{name},{time.time()-t0:.0f},{pk/1e9:.2f},{platform.system()} {os.cpu_count()}核\n")


def load():
    from scipy.io import loadmat
    h = sorted((ROOT / "data").rglob("YelpChi.mat"))
    if not h: raise FileNotFoundError("缺少 data/YelpChi/YelpChi.mat，见 docs/community_risk/README.md 的下载说明")
    m = loadmat(h[0], spmatrix=True) if "spmatrix" in loadmat.__code__.co_varnames else loadmat(h[0])
    X = np.asarray(m["features"].todense(), np.float32); y = m["label"].ravel().astype(int); return X, y, {k: sp.csr_matrix(m[v], dtype=np.float32) for k, v in REL.items()}, h[0]


def users(rur):
    """同用户边的连通分量。若每个分量都是完全图，则分量就是用户，而不是近似。"""
    n, l = connected_components(rur, directed=False); s = np.bincount(l); e = np.bincount(l, weights=np.diff(rur.indptr)); return l, bool(np.all(e == s * (s - 1)))


def split(y, ratio, seed, group=None):
    """返回 0=训练 1=开发 2=测试。group 给出时按组分层切分（组内有任一正例算正组），同组不跨集。"""
    g = np.random.default_rng(seed); gid = np.arange(len(y)) if group is None else group; k = gid.max() + 1
    strat = (np.bincount(gid, weights=y, minlength=k) > 0).astype(int) * 2 + (np.bincount(gid, minlength=k) > 1); part = np.zeros(k, int)
    for s in np.unique(strat):
        i = g.permutation(np.flatnonzero(strat == s)); a, b = int(len(i) * ratio[0]), int(len(i) * (ratio[0] + ratio[1])); part[i[a:b]] = 1; part[i[b:]] = 2
    return part[gid]


def restrict(A, src_ok):
    """只允许从 src_ok 节点接收信息（列过滤）；用于严格设定：只接入训练邻居。"""
    return sp.csr_matrix(A @ sp.diags(src_ok.astype(np.float32)))


def nbr_mean(A, X):
    d = np.diff(A.indptr) if A.has_sorted_indices and A.nnz == A.count_nonzero() else np.asarray(A.sum(1)).ravel()
    d = np.asarray(A.sum(1)).ravel(); return np.asarray(A @ X) / np.maximum(d, 1)[:, None], d


def rel_features(X, A, which=("rur", "rsr", "rtr"), degree=True, attr=True, shuffle=None):
    """分关系：度数、对数度数、邻域均值、自身−邻域均值。标签从不进入。shuffle：打乱邻居属性但保留度数。"""
    F, names = [], []; src = X if shuffle is None else X[np.random.default_rng(shuffle).permutation(len(X))]
    for r in which:
        M, d = nbr_mean(A[r], src)
        if degree: F += [d[:, None], np.log1p(d)[:, None]]; names += [f"{r}_度", f"{r}_对数度"]
        if attr:
            iso = d == 0; D = X - M; M, D = M.copy(), D.copy(); M[iso] = np.nan; D[iso] = np.nan
            F += [M, D]; names += [f"{r}_均值{i}" for i in range(X.shape[1])] + [f"{r}_偏离{i}" for i in range(X.shape[1])]
    return (np.hstack(F).astype(np.float32) if F else np.zeros((len(X), 0), np.float32)), names


def order(p, ids=None):
    """分数降序，同分按节点编号升序。"""
    return np.lexsort((np.arange(len(p)) if ids is None else ids, -np.asarray(p)))


def budget(y, p, rates):
    """K=floor(n·rate)，至少 1。"""
    y = np.asarray(y); o = order(p); out = {}
    for r in rates:
        k = max(1, int(np.floor(len(y) * r + 1e-9))); h = int(y[o[:k]].sum()); t = f"{r:.0%}"
        out.update({f"K@{t}": k, f"命中@{t}": h, f"精确率@{t}": h / k, f"召回@{t}": h / max(y.sum(), 1), f"召回上限@{t}": min(k, y.sum()) / max(y.sum(), 1), f"每千条误报@{t}": 1000 * (k - h) / k})
    return out


def full(y, p, rates):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {"n": len(y), "正例": int(np.sum(y)), "AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p), **budget(y, p, rates)}
