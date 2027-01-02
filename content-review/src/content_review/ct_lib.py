# -*- coding: utf-8 -*-
"""内容审核模块公共函数。只读旧数据与旧结果；新产物全部写到 results/content_review/<run_id>/。"""
import json, os, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))   # 复用旧的 perturb.py / common.py


class Ctx:
    def __init__(self, cfg=None):
        cfg = cfg or os.environ.get("CT_CONFIG", "configs/content_review/main.json"); self.cfg = json.loads((ROOT / cfg).read_text(encoding="utf-8")); r = self.cfg["run_id"]; self.res, self.cache = ROOT / "results/content_review" / r, ROOT / "cache/content_review" / r
        for p in (self.res, self.cache, ROOT / "logs/content_review"): p.mkdir(parents=True, exist_ok=True)

    def csv(self, n, rows):
        d = rows if hasattr(rows, "to_csv") else pd.DataFrame(rows); d.to_csv(self.res / n, index=False, encoding="utf-8-sig"); return d

    def save(self, n, o): (self.res / n).write_text(json.dumps(o, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

    def time(self, n, t0):
        f = self.res / "runtime.csv"; new = not f.exists()
        with open(f, "a", encoding="utf-8") as w: w.write(("步骤,秒,设备\n" if new else "") + f"{n},{time.time()-t0:.0f},{platform.system()} {os.cpu_count()}核\n")


def clusters(texts, thr):
    """近重复分组：归一化后字符 3-gram 的 Jaccard ≥ thr 连边，取连通分量。"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import CountVectorizer
    from perturb import normalize
    T = [normalize(t) or t for t in texts]; X = CountVectorizer(analyzer="char", ngram_range=(3, 3), binary=True, dtype=np.float32).fit_transform([t if len(t) >= 3 else (t + "###")[:3] for t in T]).tocsr()
    df = np.asarray(X.sum(0)).ravel(); X = X[:, df <= 500].tocsr(); n = np.asarray(X.sum(1)).ravel(); r, c = [], []
    for s in range(0, X.shape[0], 2000):
        G = (X[s:s + 2000] @ X.T).tocoo(); i = G.row + s; m = (i < G.col); i, j, v = i[m], G.col[m], G.data[m]; k = v / (n[i] + n[j] - v) >= thr; r.append(i[k]); c.append(j[k])
    r, c = np.concatenate(r), np.concatenate(c); return connected_components(sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(T),) * 2), directed=False)[1]


def f1_threshold(y, p):
    """在开发数据上选 F1 最高的阈值（同旧脚本网格）。"""
    from common import best_f1_threshold
    return best_f1_threshold(y, p)


def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float); b = np.minimum((p * bins).astype(int), bins - 1); return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def report(y, p, t):
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
    q = (np.asarray(p) >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, q, labels=[0, 1]).ravel()
    return {"n": len(y), "正例": int(np.sum(y)), "阈值": float(t), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn), "精确率": tp / max(tp + fp, 1), "召回": tp / max(tp + fn, 1), "正类F1": f1_score(y, q), "宏F1": f1_score(y, q, average="macro"), "AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p), "误伤率": fp / max(fp + tn, 1)}


def boot_ratio(num, den, grp, n, seed=0):
    """比例 Σnum/Σden 的簇自助法区间，按原句簇重采样。"""
    g, inv = np.unique(grp, return_inverse=True); a, b = np.bincount(inv, weights=num), np.bincount(inv, weights=den); r = np.random.default_rng(seed); o = []
    for _ in range(n): j = r.integers(0, len(g), len(g)); o.append(a[j].sum() / max(b[j].sum(), 1e-9))
    return float(np.sum(num) / max(np.sum(den), 1e-9)), float(np.quantile(o, .025)), float(np.quantile(o, .975))


def old_data():
    from common import load_cold
    return load_cold()
