# -*- coding: utf-8 -*-
"""候选召回：热门、ItemCF、作者偏好、双塔；统一候选池、统一去重口径。"""
import numpy as np, scipy.sparse as sp
from metrics import paired_boot

NEG = -1


class Hist:
    """截至某天零点（day < d）的历史。只在这里切时间，后面的召回函数拿不到未来数据。"""
    def __init__(self, S, V, nu, d):
        m = S["day"] < d
        self.d, self.nu, self.nv, self.V = d, nu, len(V["author"]), V
        self.u, self.v, self.day = S["u"][m], S["v"][m], S["day"][m]
        self.y = S["y"][m] > 0
        self.exp = np.bincount(self.v, minlength=self.nv).astype(np.int32)
        self.pool = np.flatnonzero(self.exp > 0)
        self.seen = np.unique(self.u.astype(np.int64) * self.nv + self.v)
        # 正反馈去重：同一用户同一视频只留最近一次
        pu, pv, pd = self.u[self.y], self.v[self.y], self.day[self.y]
        k = pu.astype(np.int64) * self.nv + pv; o = np.lexsort((np.arange(len(k)), k)); k = k[o]
        last = np.r_[k[1:] != k[:-1], True] if len(k) else np.zeros(0, bool)
        o = o[last]; self.pu, self.pv, self.pd = pu[o], pv[o], pd[o]
        self.order = o  # 原始时间序位置，越大越近

    def is_seen(self, u, v):
        k = np.asarray(u, np.int64) * self.nv + np.asarray(v, np.int64)
        if len(self.seen) == 0: return np.zeros(k.shape, bool)
        p = np.minimum(np.searchsorted(self.seen, k), len(self.seen) - 1)
        return self.seen[p] == k


def _seen_of(H, u):
    a, b = np.searchsorted(H.seen, [int(u) * H.nv, (int(u) + 1) * H.nv]); return H.seen[a:b] % H.nv


def _pack(ids, sc, n):
    a, b = np.full(n, NEG, np.int64), np.full(n, -np.inf, np.float32)
    m = min(n, len(ids)); a[:m], b[:m] = ids[:m], sc[:m]
    return a, b


def topn(ids, sc, n):
    """按分数降序；同分按视频编号升序，保证可复现。"""
    if len(ids) > 4 * n:
        th = np.partition(sc, len(sc) - n)[len(sc) - n]; k = sc >= th; ids, sc = ids[k], sc[k]
    o = np.lexsort((ids, -sc))[:n]
    return ids[o], sc[o]


def popular(H, users, n, window):
    m = H.pd >= H.d - window
    c = np.bincount(H.pv[m], minlength=H.nv); ids = np.flatnonzero(c); ids, s = topn(ids, c[ids].astype(np.float32), n + 3000)
    A, B = [], []
    for u in users:
        k = ~H.is_seen(np.full(len(ids), u), ids); a, b = _pack(ids[k], s[k], n); A.append(a); B.append(b)
    return np.array(A), np.array(B)


def itemcf(H, users, n, alpha, half_life, hist_len=200, min_pos=2):
    """sim(i,j) = Σ_{共同喜欢的用户 w} 1/log(1+n_w) / (n_i·n_j)^alpha，score(u,j)=Σ_{i∈u最近历史} 衰减·sim(i,j)。
    不展开视频×视频方阵：先算 历史·R^T（用户×用户），再乘回 R，与逐对计算完全等价（见单元测试）。"""
    n_i = np.bincount(H.pv, minlength=H.nv); keep = np.flatnonzero(n_i >= min_pos)
    A, B = np.full((len(users), n), NEG, np.int64), np.full((len(users), n), -np.inf, np.float32)
    if len(keep) == 0: return A, B
    col = np.full(H.nv, -1, np.int64); col[keep] = np.arange(len(keep)); m = col[H.pv] >= 0
    pu, pc, pd, od = H.pu[m], col[H.pv[m]], H.pd[m], H.order[m]
    nrm = (n_i[keep].astype(np.float64) ** -alpha).astype(np.float32)
    R = sp.csr_matrix((nrm[pc], (pu, pc)), shape=(H.nu, len(keep)), dtype=np.float32)
    n_w = np.bincount(H.pu, minlength=H.nu); W = 1 / np.log1p(np.maximum(n_w, 1)).astype(np.float32)
    # 每个用户最近 hist_len 条
    o = np.lexsort((-od, pu)); su = pu[o]; st = np.searchsorted(su, np.arange(H.nu + 1)); rk = np.arange(len(o)) - st[su]
    o = o[rk < hist_len]
    h = sp.csr_matrix((0.5 ** ((H.d - 1 - pd[o]) / half_life), (pu[o], pc[o])), shape=(H.nu, len(keep)), dtype=np.float32)
    Z = np.asarray((h[users] @ R.T).todense()) * W[None, :]
    RT = R.T.tocsr()
    for s in range(0, len(users), 64):
        us = np.asarray(users[s:s + 64]); sc = np.asarray(RT @ Z[s:s + 64].T).T
        for i, u in enumerate(us):
            z = col[_seen_of(H, u)]; sc[i][z[z >= 0]] = 0; j = np.flatnonzero(sc[i] > 0)
            ids, x = topn(keep[j], sc[i][j], n); A[s + i], B[s + i] = _pack(ids, x, n)
    return A, B


def author_route(H, users, n, half_life, max_author=100, per_author=30):
    """用户近期喜欢的作者 → 候选池里这些作者的其他视频，按 作者偏好 ×（1+log 正反馈数）× 发布新鲜度 排。"""
    V = H.V; au = V["author"]
    n_i = np.bincount(H.pv, minlength=H.nv)[H.pool]
    age = np.where(V["upload"][H.pool] < -9000, 400, np.clip(H.d - V["upload"][H.pool], 0, 400))
    q = ((1 + np.log1p(n_i)) * 0.5 ** (age / 14.0)).astype(np.float32)
    o = np.lexsort((-q, au[H.pool])); P, Q, PA = H.pool[o], q[o], au[H.pool][o]
    A, B = [], []
    ou = np.argsort(H.pu, kind="stable"); st = np.searchsorted(H.pu[ou], np.arange(H.nu + 1))
    for u in users:
        j = ou[st[u]:st[u + 1]]
        if len(j) == 0: a, b = _pack([], [], n); A.append(a); B.append(b); continue
        ua, inv = np.unique(au[H.pv[j]], return_inverse=True)
        w = np.bincount(inv, weights=0.5 ** ((H.d - 1 - H.pd[j]) / half_life)); k = np.argsort(-w, kind="stable")[:max_author]
        lo = np.searchsorted(PA, ua[k]); hi = np.minimum(np.searchsorted(PA, ua[k], side="right"), lo + per_author + 50)
        ln = hi - lo; idx = np.repeat(lo - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
        v = P[idx]; s = Q[idx] * np.repeat(w[k], ln).astype(np.float32); m = ~H.is_seen(np.full(len(v), u), v)
        ids, x = topn(v[m], s[m], n); a, b = _pack(ids, x, n); A.append(a); B.append(b)
    return np.array(A), np.array(B)


def fuse(lists, weights, n, c=60):
    """加权倒数排名融合。返回 (候选 [用户, n], 分数)。同分按视频编号。"""
    names = [k for k in lists if weights.get(k, 0) > 0]; nq = len(next(iter(lists.values())))
    A, B = np.full((nq, n), NEG, np.int64), np.full((nq, n), -np.inf, np.float32)
    for i in range(nq):
        ids = np.concatenate([lists[k][i] for k in names]); w = np.concatenate([weights[k] / (c + 1 + np.arange(lists[k].shape[1])) for k in names])
        m = ids >= 0; uq, inv = np.unique(ids[m], return_inverse=True)
        if len(uq): A[i], B[i] = _pack(*topn(uq, np.bincount(inv, weights=w[m]).astype(np.float32), n), n)
    return A, B


def fill(main, pop, n):
    """空缺用热门补位。"""
    out = main.copy()
    for i in range(len(out)):
        h = out[i][out[i] >= 0]
        if len(h) < n:
            p = pop[i][pop[i] >= 0]; h = np.r_[h, p[~np.isin(p, h)]][:n]; out[i] = NEG; out[i, :len(h)] = h
    return out


class Targets:
    """某天每个用户的正反馈视频（去重）。new_only：去掉此前已曝光给该用户的，与召回的已看过滤同口径。"""
    def __init__(self, S, H, d, users):
        m = (S["day"] == d) & (S["y"] > 0); k = np.unique(S["u"][m].astype(np.int64) * H.nv + S["v"][m])
        self.raw_n = np.bincount((k // H.nv).astype(int), minlength=H.nu)[users]
        old = H.is_seen(k // H.nv, k % H.nv); k = k[~old]
        self.keys, self.nv = k, H.nv; u = (k // H.nv).astype(int); inpool = H.exp[k % H.nv] > 0
        self.n = np.bincount(u, minlength=H.nu)[users]; self.n_cov = np.bincount(u[inpool], minlength=H.nu)[users]

    def hits(self, users, L):
        k = np.asarray(users, np.int64)[:, None] * self.nv + L
        return np.isin(k, self.keys) & (L >= 0)


def summarize(hit, n, ks):
    """hit [q, N]；n 每个查询的目标数。无正例查询不计入。"""
    ok = n > 0; h, n = hit[ok], n[ok]; r = {"查询数": int(ok.sum())}
    for k in ks:
        c = h[:, :k].sum(1); r[f"Recall@{k}"] = float((c / n).mean()); r[f"HitRate@{k}"] = float((c > 0).mean()); r[f"命中数@{k}"] = int(c.sum())
    return r
