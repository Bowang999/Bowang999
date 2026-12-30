# -*- coding: utf-8 -*-
"""指标。每个函数都有手算小例子对照（tests/test_metrics.py）。"""
import numpy as np


def recall_at_k(rec, target, k):
    """rec：推荐列表（按顺序）；target：目标集合。分母是目标总数，不做截断。"""
    t = set(target)
    return len(set(list(rec)[:k]) & t) / len(t) if t else np.nan


def ndcg_at_k(rec, target, k):
    t = set(target)
    if not t: return np.nan
    dcg = sum(1 / np.log2(i + 2) for i, v in enumerate(list(rec)[:k]) if v in t)
    return dcg / sum(1 / np.log2(i + 2) for i in range(min(k, len(t))))


def _rank_avg(s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); ss = s[o]
    b = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]]); e = np.r_[b[1:], len(s)]
    r[o] = np.repeat((b + e + 1) / 2.0, e - b)
    return r


def auc(y, s):
    """秩和公式，同分取平均名次；单一类别返回 nan。"""
    y = np.asarray(y).astype(bool); p = y.sum(); n = len(y) - p
    if p == 0 or n == 0: return np.nan
    return (_rank_avg(np.asarray(s, dtype=np.float64))[y].sum() - p * (p + 1) / 2) / (p * n)


def user_auc(u, y, s):
    """每个用户的 AUC 和曝光量。单类别用户为 nan。"""
    u = np.asarray(u); o = np.argsort(u, kind="stable")
    u, y, s = u[o], np.asarray(y)[o], np.asarray(s)[o]
    b = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]); e = np.r_[b[1:], len(u)]
    return u[b], np.array([auc(y[i:j], s[i:j]) for i, j in zip(b, e)]), e - b


def gauc(u, y, s):
    """按曝光量加权的分用户 AUC；单类别用户不计入，返回 (gauc, 有效用户数, 有效曝光占比)。"""
    _, a, w = user_auc(u, y, s); ok = ~np.isnan(a)
    if not ok.any(): return np.nan, 0, 0.0
    return float((a[ok] * w[ok]).sum() / w[ok].sum()), int(ok.sum()), float(w[ok].sum() / w.sum())


def logloss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7); y = np.asarray(y)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def ece(y, p, bins=10):
    p = np.asarray(p); y = np.asarray(y); b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def paired_boot(d, w=None, n=1000, seed=0):
    """d：每个用户的差值（或加权差值的分子），w：每个用户的权重。按用户重采样，返回 (均值, 2.5%, 97.5%)。"""
    d = np.asarray(d, float); w = np.ones(len(d)) if w is None else np.asarray(w, float)
    ok = ~np.isnan(d); d, w = d[ok], w[ok]; rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        j = rng.integers(0, len(d), len(d)); out[i] = (d[j] * w[j]).sum() / w[j].sum()
    return float((d * w).sum() / w.sum()), float(np.quantile(out, .025)), float(np.quantile(out, .975))
