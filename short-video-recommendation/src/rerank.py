# -*- coding: utf-8 -*-
"""重排：作者去重、MMR；以及列表多样性。"""
import numpy as np


def author_cap(ids, score, author, n, cap):
    """按分数取前 n，同一作者最多 cap 条；不够时用被挤掉的按原序补齐。返回 (列表, {被去重视频: 原因})。"""
    out, cnt, why, late = [], {}, {}, []
    for v in ids[np.argsort(-score, kind="stable")]:
        a = int(author[v])
        if len(out) >= n: break
        if cnt.get(a, 0) >= cap: why[int(v)] = f"作者{a}已有{cap}条"; late.append(v); continue
        out.append(v); cnt[a] = cnt.get(a, 0) + 1
    return np.array((out + late)[:n], np.int64), why


def sim(a1, t1, a2, t2):
    """同作者=1，同标签=0.5，否则 0。"""
    return np.where(a1 == a2, 1.0, np.where((t1 == t2) & (t1 > 0), 0.5, 0.0))


def mmr(ids, score, author, tag, n, lam):
    """λ·相关性 −(1−λ)·与已选最大相似度；相关性先做 0-1 归一。"""
    if len(ids) == 0: return ids
    r = np.asarray(score, float); r = (r - r.min()) / (r.max() - r.min() + 1e-12); a, t = author[ids], tag[ids]
    mx, left, out = np.zeros(len(ids)), np.ones(len(ids), bool), []
    for _ in range(min(n, len(ids))):
        g = np.where(left, lam * r - (1 - lam) * mx, -np.inf); i = int(np.argmax(g)); out.append(i); left[i] = False; mx = np.maximum(mx, sim(a, t, a[i], t[i]))
    return ids[np.array(out)]


def diversity(L, author, tag):
    L = L[L >= 0]
    if len(L) < 2: return dict(作者数=len(L), 作者重复率=0.0, 标签数=len(L), 列表内相似度=0.0)
    a, t = author[L], tag[L]; k = len(L); s = sim(a[:, None], t[:, None], a[None], t[None])
    return dict(作者数=len(np.unique(a)), 作者重复率=1 - len(np.unique(a)) / k, 标签数=len(np.unique(t)), 列表内相似度=float((s.sum() - np.trace(s)) / (k * (k - 1))))
