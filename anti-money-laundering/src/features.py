# -*- coding: utf-8 -*-
"""特征。
A 组：当前交易自身属性。B 组：两端账户的严格历史（时间戳 < t）。C 组：资金网络特征，只读评分前已经结束的快照。
快照：每 6 小时一个，快照 k 只含时间 < k*6h 的交易；目标交易用它所在时段开始时的快照，因此看不到同一时段内的任何边。
同一时间戳的交易互相不可见。不同币种的金额不相加：金额统计都在“账户+币种”内做。"""
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import *

SNAP = CFG["snapshot_hours"] * 60
H24, H72 = 1440, 4320


class Index:
    """事件按 (key, t) 排序；查询 (key, t) 严格更早、可带窗口的计数、求和、去重数、最近值。"""

    def __init__(s, key, t):
        key = np.asarray(key, np.int64)
        k = key * 10 ** 6 + np.asarray(t, np.int64)
        s.o = np.argsort(k, kind="stable").astype(np.int32)
        s.ks = k[s.o]

    def at(s, qk, qt):
        qk = np.asarray(qk, np.int64) * 10 ** 6
        s.q, s.lo0, s.hi = qk + np.asarray(qt, np.int64), np.searchsorted(s.ks, qk), np.searchsorted(s.ks, qk + np.asarray(qt, np.int64))
        return s

    def n(s, w=None):
        return (s.hi - (s.lo0 if w is None else np.maximum(np.searchsorted(s.ks, s.q - w), s.lo0))).astype("float32")

    def total(s, v, w=None):
        c = np.r_[0.0, np.cumsum(np.asarray(v, float)[s.o])]
        return c[s.hi] - c[s.lo0 if w is None else np.maximum(np.searchsorted(s.ks, s.q - w), s.lo0)]

    def last(s, v):
        return np.where(s.hi > s.lo0, np.asarray(v, float)[s.o[np.maximum(s.hi - 1, 0)]], np.nan)

    def distinct(s, v):
        z = s.ks // 10 ** 6 * 10 ** 7 + np.asarray(v, np.int64)[s.o]
        f = ~pd.Series(z).duplicated().to_numpy()
        c = np.r_[0, np.cumsum(f)]
        return (c[s.hi] - c[s.lo0]).astype("float32")


def attr_features(q):
    o = pd.DataFrame(index=q.index)
    o["amt_log"] = np.log1p(q.amt_paid)
    o["cur_paid"], o["cur_recv"], o["fmt"] = q.cur_paid, q.cur_recv, q.fmt
    o["cross_cur"] = (q.cur_paid != q.cur_recv)
    o["is_self"] = (q.src == q.dst)
    o["same_bank"] = q.same_bank
    o["hour"] = q.t // 60 % 24
    o["amt_round"] = (q.amt_paid % 100 == 0)
    return o.astype("float32")


def hist_features(d, q, ach):
    """d：全部交易（已按 t 排序）；q：需要特征的行。"""
    t, f = d.t.to_numpy(), {}
    out, inn = Index(d.src, t), Index(d.dst, t)
    a = (d.fmt == ach).to_numpy()
    outA, innA = Index(d.src[a], t[a]), Index(d.dst[a], t[a])
    for r, node in (("s", q.src), ("d", q.dst)):
        for nm, I, oth in (("out", out, d.dst), ("in", inn, d.src)):
            I.at(node, q.t)
            p = f"{r}_{nm}"
            f[p + "_n"], f[p + "_n24"], f[p + "_n72"], f[p + "_uniq"] = I.n(), I.n(H24), I.n(H72), I.distinct(oth)
            f[p + "_gap"] = q.t.to_numpy() - I.last(t)
        for nm, I in (("out", outA), ("in", innA)):
            I.at(node, q.t)
            f[f"{r}_{nm}_ach24"], f[f"{r}_{nm}_ach72"] = I.n(H24), I.n(H72)
        f[f"{r}_new"] = (f[f"{r}_out_n"] + f[f"{r}_in_n"] == 0)
    del out, inn, outA, innA, I
    ap, ar = d.amt_paid.to_numpy(), d.amt_recv.to_numpy()
    OC, IC = Index(d.src.to_numpy(np.int64) * 32 + d.cur_paid.to_numpy(), t), Index(d.dst.to_numpy(np.int64) * 32 + d.cur_recv.to_numpy(), t)
    v = q.amt_paid.to_numpy()
    ks, kd = q.src.to_numpy(np.int64) * 32 + q.cur_paid.to_numpy(), q.dst.to_numpy(np.int64) * 32 + q.cur_recv.to_numpy()
    with np.errstate(all="ignore"):
        OC.at(ks, q.t)
        f["s_out_samecur_n"], f["s_amt_ratio"] = OC.n(), np.log((v + 1) / (OC.total(ap) / OC.n() + 1))
        IC.at(ks, q.t)                                         # 付款账户此前同币种收款：资金过手的迹象
        f["s_in_samecur_24"], f["s_pass_last"] = np.log1p(np.maximum(IC.total(ar, H24), 0)), np.abs(np.log((v + 1) / (IC.last(ar) + 1)))
        f["s_pass_sum24"] = np.where(IC.n(H24) > 0, np.log((v + 1) / (np.maximum(IC.total(ar, H24), 0) + 1)), np.nan)
        IC.at(kd, q.t)
        f["d_in_samecur_n"], f["d_amt_ratio"] = IC.n(), np.log((q.amt_recv.to_numpy() + 1) / (IC.total(ar) / IC.n() + 1))
    del OC, IC
    N = int(max(d.src.max(), d.dst.max())) + 1
    P = Index(d.src.to_numpy(np.int64) * N + d.dst.to_numpy(), t)
    P.at(q.src.to_numpy(np.int64) * N + q.dst.to_numpy(), q.t)
    f["pair_n"], f["pair_gap"] = P.n(), q.t.to_numpy() - P.last(t)
    P.at(q.dst.to_numpy(np.int64) * N + q.src.to_numpy(), q.t)
    f["rev_pair_n"], f["rev_pair_gap"] = P.n(), q.t.to_numpy() - P.last(t)
    return pd.DataFrame({k: np.asarray(x, "float32") for k, x in f.items()}, index=q.index)


def dot_pairs(A, B, i, j, chunk=200000):
    """逐对计算 A[i,:]·B[j,:]。"""
    r = np.empty(len(i), "float32")
    for k in range(0, len(i), chunk):
        r[k:k + chunk] = np.asarray(A[i[k:k + chunk]].multiply(B[j[k:k + chunk]]).sum(1)).ravel()
    return r


def net_one(h, s, d, N, ach):
    """h：快照内的历史边（不含自转账）；(s,d)：目标账户对。返回资金网络特征。"""
    def adj(x):
        A = sp.csr_matrix((np.ones(len(x), "float32"), (x.src, x.dst)), shape=(N, N))
        A.data[:] = 1                                          # 去重后的有向对手关系
        return A
    f = {}
    for nm, x in (("all", h), ("ach", h[h.fmt == ach])):
        A = adj(x)
        AT = A.T.tocsr()
        od, idg = np.diff(A.indptr).astype("float32"), np.diff(AT.indptr).astype("float32")
        f[f"{nm}_s_fanout"], f[f"{nm}_s_fanin"], f[f"{nm}_d_fanout"], f[f"{nm}_d_fanin"] = od[s], idg[s], od[d], idg[d]
        up, down = AT @ idg, A @ od                            # 两跳上游 / 下游规模
        f[f"{nm}_s_up2"], f[f"{nm}_d_down2"], f[f"{nm}_s_down2"], f[f"{nm}_d_up2"] = up[s], down[d], down[s], up[d]
        hub = np.flatnonzero((od > CFG["hub_degree_cap"]) | (idg > CFG["hub_degree_cap"]))
        k = np.ones(N, "float32")
        k[hub] = 0
        K = sp.diags(k)
        Ac = (K @ A @ K).tocsr()
        Ac.eliminate_zeros()
        AcT = Ac.T.tocsr()
        f[f"{nm}_scatter_gather"] = dot_pairs(Ac, AcT, s, d)   # s→x→d 的中间账户数
        f[f"{nm}_cycle3"] = dot_pairs(Ac, AcT, d, s)           # d→x→s：加上当前边构成三角环
        f[f"{nm}_common_src"] = dot_pairs(AcT, AcT, s, d)      # 共同的上游付款人
        f[f"{nm}_common_dst"] = dot_pairs(Ac, Ac, s, d)        # 共同的下游收款人
        if nm == "ach":
            A2 = (Ac @ Ac).tocsr()
            # d→x→y→s 与 s→x→y→d 的路径数。矩阵乘法数的是“走法”，要减去 x、y 就是双方自己的往返（如 d→s→d→s）
            rec, e_ds, e_sd = np.asarray(A2.diagonal()).ravel(), np.asarray(Ac[d, s]).ravel(), np.asarray(Ac[s, d]).ravel()
            f["ach_cycle4"] = dot_pairs(A2, AcT, d, s) - e_ds * (rec[s] + rec[d]) + e_ds * e_sd
            f["ach_path3"] = dot_pairs(A2, AcT, s, d) - e_sd * (rec[s] + rec[d]) + e_sd * e_ds
            _, lab = sp.csgraph.connected_components(A, directed=False)
            size = np.bincount(lab)
            f["ach_comp_s"], f["ach_comp_d"], f["ach_same_comp"] = size[lab[s]], size[lab[d]], (lab[s] == lab[d]) & (size[lab[s]] > 1)
    return pd.DataFrame({k: np.asarray(v, "float32") for k, v in f.items()})


def net_features(d, q, ach, window_h, budget):
    """按快照分块计算并缓存；窗口 0 表示从头累计。"""
    N = int(max(d.src.max(), d.dst.max())) + 1
    dd, snap = d[d.src != d.dst][["t", "src", "dst", "fmt"]], (q.t // SNAP).to_numpy()
    t = dd.t.to_numpy()
    out = WORK / f"net_{window_h}h"
    out.mkdir(exist_ok=True)
    for k in np.unique(snap):
        fl = out / f"{k:03d}.parquet"
        if fl.exists():
            continue
        if time.time() - T0 > budget:
            print("PAUSE net", window_h, k); sys.exit(3)
        hi = np.searchsorted(t, k * SNAP)
        lo = np.searchsorted(t, k * SNAP - window_h * 60) if window_h else 0
        i = np.flatnonzero(snap == k)
        z = q.iloc[i][["src", "dst"]]
        u = z.drop_duplicates().reset_index(drop=True)
        F = net_one(dd.iloc[lo:hi], u.src.to_numpy(), u.dst.to_numpy(), N, ach)
        m = z.merge(pd.concat([u, F], axis=1), on=["src", "dst"], how="left", validate="m:1").drop(columns=["src", "dst"])
        m.insert(0, "qi", i.astype("int32"))
        m.to_parquet(fl, index=False)
    R = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("*.parquet"))]).sort_values("qi")
    assert len(R) == len(q)
    R = R.drop(columns="qi").reset_index(drop=True)
    return R


def load():
    d = pd.read_parquet(WORK / "tx.parquet")
    codes = json.load(open(WORK / "codes.json"))
    nodes = pd.read_parquet(WORK / "nodes.parquet").key
    bank = pd.factorize(nodes.str.split("|").str[0])[0]
    d["same_bank"] = (bank[d.src] == bank[d.dst]).astype("int8")
    d["day"] = (d.t // DAY + 1).astype("int16")
    d["split"] = split_of(d.day)
    return d, codes, nodes


def select_rows(d):
    """训练期：全部阳性 + 每天随机抽固定数量的阴性（带权重还原原始比例）；验证、测试：全部交易，保持原始比例。"""
    rng = np.random.default_rng(CFG["seed"])
    keep, w = [], []
    for day, g in d[d.split == 1].groupby("day"):
        pos, neg = g.index[g.y == 1].to_numpy(), g.index[g.y == 0].to_numpy()
        m = min(CFG["train_neg_per_day"], len(neg))
        keep += [pos, rng.choice(neg, m, replace=False)]
        w += [np.ones(len(pos)), np.full(m, len(neg) / m)]
    keep, w = np.concatenate(keep), np.concatenate(w)
    ev = d.index[(d.split == 2) | (d.split == 3)].to_numpy()
    i, w = np.concatenate([keep, ev]), np.concatenate([w, np.ones(len(ev))])
    o = np.argsort(i)
    q = d.loc[i[o]].copy()
    q["w"] = w[o].astype("float32")
    q["di"] = i[o].astype("int32")
    return q.reset_index(drop=True)


def main(budget=1e9):
    d, codes, _ = load()
    if not (WORK / "q.parquet").exists():
        select_rows(d).to_parquet(WORK / "q.parquet", index=False)
    q = pd.read_parquet(WORK / "q.parquet")
    ach = codes["formats"].index("ACH")
    if not (WORK / "feat_AB.parquet").exists():
        B = hist_features(d[["t", "src", "dst", "amt_paid", "amt_recv", "cur_paid", "cur_recv", "fmt"]], q, ach)
        A = attr_features(q)
        json.dump(dict(A=list(A), B=list(B)), open(WORK / "cols_AB.json", "w"))
        pd.concat([A, B], axis=1, copy=False).to_parquet(WORK / "feat_AB.parquet", index=False)
        print("A/B 特征完成", A.shape, B.shape, round(time.time() - T0), flush=True)
    for w in CFG["graph_windows_hours"]:
        f = WORK / f"feat_C_{w}h.parquet"
        if not f.exists():
            net_features(d, q, ach, w, budget).to_parquet(f, index=False)
            print("C 特征完成，窗口", w or "全部", round(time.time() - T0), flush=True)


T0 = time.time()
if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9)
