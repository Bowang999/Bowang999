# -*- coding: utf-8 -*-
"""D 层：GraphSAGE 编码历史邻居 + 边分类器。
信息范围与 C 组一致：消息传递只读取目标交易所在 6 小时时段开始之前的边（快照），当前边只进入解码器。
每个账户分别取最近的若干条转出边和转入边（保留方向、时间、金额、支付方式和重复交易），两层聚合。
变体：D_sage（解码器含当前属性+B 组历史）、D_sage_noB（不含 B 组）、M_mlp（同一解码器、没有图，作对照）、D_gat（注意力聚合）。
用法：python gnn.py <时间预算秒>；返回码 3 表示未完成，重跑即续。"""
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from common import *
from features import SNAP, load

T0 = time.time()
G = CFG["gnn"]
F1, F2 = G["neighbors"], max(2, G["neighbors"] // 2)
torch.set_num_threads(4)


class History:
    """账户历史索引：任意（账户，截止时间）取最近 K 条转出/转入边，截止时间严格更早。"""

    def __init__(s, d, ach, window_h, stats):
        m = (d.src != d.dst).to_numpy()
        e = d[m]
        s.t = e.t.to_numpy(np.int64)
        s.W = window_h * 60 if window_h else 10 ** 6
        fmt = np.eye(8, dtype="float32")[e.fmt.to_numpy()]
        z = lambda v, c: ((np.log1p(v.to_numpy()) - stats["mu"][c.to_numpy()]) / stats["sd"][c.to_numpy()]).astype("float32")
        s.ef = np.concatenate([z(e.amt_paid, e.cur_paid)[:, None], (e.cur_paid != e.cur_recv).to_numpy("float32")[:, None], e.same_bank.to_numpy("float32")[:, None], fmt], 1)
        s.ind, isach = {}, (e.fmt == ach).to_numpy()
        for nm, a, b in (("out", e.src, e.dst), ("in", e.dst, e.src)):
            k = a.to_numpy(np.int64) * 10 ** 6 + s.t
            o = np.argsort(k, kind="stable")
            f = ~pd.Series(a.to_numpy(np.int64)[o] * 10 ** 7 + b.to_numpy(np.int64)[o]).duplicated().to_numpy()
            s.ind[nm] = dict(k=k[o], o=o, other=b.to_numpy()[o], cu=np.r_[0, np.cumsum(f)], ca=np.r_[0, np.cumsum(isach[o])])

    def look(s, nm, node, T):
        I = s.ind[nm]
        b = node.astype(np.int64) * 10 ** 6
        hi = np.searchsorted(I["k"], b + T)
        lo0 = np.searchsorted(I["k"], b)
        return I, np.maximum(np.searchsorted(I["k"], b + T - s.W), lo0), hi, lo0

    def node_feat(s, node, T):
        r = []
        for nm in ("out", "in"):
            I, lo, hi, lo0 = s.look(nm, node, T)
            n24 = hi - np.maximum(np.searchsorted(I["k"], node.astype(np.int64) * 10 ** 6 + T - 1440), lo0)
            gap = np.where(hi > lo, np.log1p(T - I["k"][np.maximum(hi - 1, 0)] % 10 ** 6), 10.)
            r += [np.log1p(hi - lo), np.log1p(n24), np.log1p(I["cu"][hi] - I["cu"][lo]), np.log1p(I["ca"][hi] - I["ca"][lo]), gap / 10]
        return np.stack(r, 1).astype("float32")

    def neigh(s, nm, node, T, K):
        I, lo, hi, _ = s.look(nm, node, T)
        p = hi[:, None] - 1 - np.arange(K)[None]
        m = p >= lo[:, None]
        p = np.maximum(p, 0)
        ei = I["o"][p]
        gap = np.log1p(np.maximum(T[:, None] - s.t[ei], 0)).astype("float32") / 10
        return I["other"][p], np.concatenate([s.ef[ei], gap[..., None]], 2), m


NF, EF = 10, 12


class Conv(nn.Module):
    def __init__(s, h, att):
        super().__init__()
        s.msg = nn.ModuleDict({k: nn.Sequential(nn.Linear(h + EF, h), nn.ReLU()) for k in ("out", "in")})
        s.att = nn.ModuleDict({k: nn.Linear(h + EF + h, 1) for k in ("out", "in")}) if att else None
        s.up = nn.Sequential(nn.Linear(h + 4 * h, h), nn.ReLU())

    def forward(s, me, nb):
        z = [me]
        for k in ("out", "in"):
            h, e, m = nb[k]
            x = torch.cat([h, e], 2)
            g = s.msg[k](x) * m[..., None]
            if s.att is not None:
                a = torch.nn.functional.leaky_relu(s.att[k](torch.cat([x, me[:, None].expand(-1, x.shape[1], -1)], 2))).masked_fill(~m[..., None], -1e9)
                mean = (torch.softmax(a, 1) * g).sum(1)
            else:
                mean = g.sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            z += [mean, g.max(1).values]
        return s.up(torch.cat(z, 1))


class Model(nn.Module):
    def __init__(s, n_dec, graph=True, att=False, h=G["hidden"]):
        super().__init__()
        s.graph = graph
        if graph:
            s.inp, s.c1, s.c2 = nn.Sequential(nn.Linear(NF, h), nn.ReLU()), Conv(h, att), Conv(h, att)
        s.dec = nn.Sequential(nn.Linear(n_dec + (3 * h if graph else 0), 128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(s, H, node, T):
        """node, T：numpy，一一对应。两层：先算邻居的第一层表示，再聚合到自己。"""
        def l1(n, t):
            nb = {}
            for k in ("out", "in"):
                o, e, m = H.neigh(k, n, t, F2)
                f = H.node_feat(o.ravel(), np.repeat(t, F2)).reshape(len(n), F2, NF)
                nb[k] = (s.inp(torch.from_numpy(f)), torch.from_numpy(e), torch.from_numpy(m))
            return s.c1(s.inp(torch.from_numpy(H.node_feat(n, t))), nb)
        nb, L, M = {}, [node], [T]
        for k in ("out", "in"):
            o, e, m = H.neigh(k, node, T, F1)
            nb[k] = (o, e, m)
            L.append(o[m]); M.append(np.repeat(T[:, None], F1, 1)[m])
        u, inv = np.unique(np.concatenate(L).astype(np.int64) * 10 ** 6 + np.concatenate(M), return_inverse=True)      # 同一（账户，时点）只算一次
        z = l1((u // 10 ** 6).astype(np.int64), u % 10 ** 6)[torch.from_numpy(inv)]
        me, p, q = z[:len(node)], len(node), {}
        for k in ("out", "in"):
            o, e, m = nb[k]
            c = int(m.sum())
            h = torch.zeros(len(node), F1, z.shape[1]).masked_scatter(torch.from_numpy(m)[..., None], z[p:p + c])
            p += c
            q[k] = (h, torch.from_numpy(e), torch.from_numpy(m))
        return s.c2(me, q)

    def forward(s, H, sn, dn, T, x):
        if not s.graph:
            return s.dec(x).squeeze(1)
        z = s.encode(H, np.concatenate([sn, dn]), np.concatenate([T, T]))
        a, b = z[:len(sn)], z[len(sn):]
        return s.dec(torch.cat([a, b, a * b, x], 1)).squeeze(1)


def decoder_inputs(q, use_b, stats):
    """逐列标准化，以 float16 保存，避免一次性占用数 GB。均值方差只用训练行。"""
    f = WORK / f"dec_{'AB' if use_b else 'A'}.npy"
    if not f.exists():
        import pyarrow.parquet as pq
        c, F = json.load(open(WORK / "cols_AB.json")), pq.ParquetFile(WORK / "feat_AB.parquet")
        tr, n, out = (q.split == 1).to_numpy(), len(q), []
        for x in ["fmt", "cur_paid"] + [x for x in c["A"] if x not in ("fmt", "cur_paid", "cur_recv", "hour")] + (c["B"] if use_b else []):
            v = F.read([x]).column(0).to_numpy().astype("float32")
            if x in ("fmt", "cur_paid"):
                out.append(np.eye(8 if x == "fmt" else 16, dtype="float16")[v.astype(int)])
                continue
            m = np.isnan(v)
            v = np.sign(v) * np.log1p(np.abs(v))
            v = np.clip((v - np.nanmean(v[tr])) / (np.nanstd(v[tr]) + 1e-6), -5, 5)
            v[m] = 0
            out.append(v.astype("float16")[:, None])
            if m[tr].mean() > .01:
                out.append(m.astype("float16")[:, None])
        out.append(np.clip((np.log1p(q.amt_paid.to_numpy()) - stats["mu"][q.cur_paid]) / stats["sd"][q.cur_paid], -5, 5).astype("float16")[:, None])
        k = sum(o.shape[1] for o in out)
        M, j = np.empty((n, k), "float16"), 0
        while out:
            o = out.pop(0)
            M[:, j:j + o.shape[1]] = o
            j += o.shape[1]
        np.save(f, M)
        return M
    return np.load(f)


def main(budget=1e9, only=None):
    d, codes, _ = load()
    q = pd.read_parquet(WORK / "q.parquet")
    ach = codes["formats"].index("ACH")
    g = d[d.split <= 1].groupby("cur_paid").amt_paid.apply(lambda v: pd.Series(dict(mu=np.log1p(v).mean(), sd=np.log1p(v).std() + 1e-6))).unstack()     # 金额标准化只用训练期及以前
    stats = {k: g[k].reindex(range(16)).fillna(g[k].mean()).to_numpy() for k in ("mu", "sd")}
    if not (WORK / "window.json").exists():
        sys.exit("先运行 tabular.py 选出图窗口")
    cw = json.load(open(WORK / "window.json"))["window"]
    H = History(d, ach, cw, stats)
    del d
    y, sn, dn, T = q.y.to_numpy("float32"), q.src.to_numpy(np.int64), q.dst.to_numpy(np.int64), (q.t.to_numpy(np.int64) // SNAP) * SNAP
    tr, va = q.split.to_numpy() == 1, q.split.to_numpy() == 2
    pos, neg = np.flatnonzero(tr & (y == 1)), np.flatnonzero(tr & (y == 0))
    r0 = np.random.default_rng(1)
    vn = np.flatnonzero(va & (y == 0))
    vs = np.sort(np.concatenate([np.flatnonzero(va & (y == 1)), r0.choice(vn, min(60000, len(vn)), replace=False)]))        # 每轮早停用的验证子集；按抽样率加权还原
    vw = np.where(y[vs] == 1, 1.0, len(vn) / min(60000, len(vn)))
    for name, use_b, graph, att in (("M_mlp", True, False, False), ("D_sage", True, True, False), ("D_sage_noB", False, True, False), ("D_gat", True, True, True)):
        if only and name not in only:
            continue
        fp, ck = WORK / f"pred_{name}.npy", WORK / f"ck_{name}.pt"
        if fp.exists():
            continue
        X = decoder_inputs(q, use_b, stats)
        torch.manual_seed(CFG["seed"])
        net = Model(X.shape[1], graph, att)
        opt = torch.optim.AdamW(net.parameters(), G["lr"], weight_decay=1e-4)
        st = dict(ep=0, best=-1., bad=0, sec=0., log=[], best_state=None, infer=0., done=0)
        if ck.exists():
            c = torch.load(ck, weights_only=False)
            net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); st = c["st"]
        fwd = lambda i: net(H, sn[i], dn[i], T[i], torch.from_numpy(np.asarray(X[i], dtype="float32")))
        long = 0
        while st["ep"] < G["epochs"] and st["bad"] < G["patience"]:
            if time.time() - T0 + long * 1.15 > budget:
                print("PAUSE", name, st["ep"]); sys.exit(3)
            t = time.time()
            rg = np.random.default_rng(1000 + st["ep"])
            torch.manual_seed(1000 + st["ep"])
            ix = rg.permutation(np.concatenate([pos, rg.choice(neg, min(len(neg), len(pos) * G["neg_per_pos"]), replace=False)]))
            net.train()
            for k in range(0, len(ix), G["batch"]):
                b = np.sort(ix[k:k + G["batch"]])
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(fwd(b), torch.from_numpy(y[b])).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
            net.eval()
            with torch.no_grad():
                p = np.concatenate([fwd(vs[k:k + 4096]).numpy() for k in range(0, len(vs), 4096)])
            ap = float(average_precision_score(y[vs], p, sample_weight=vw))
            st["ep"] += 1
            long = time.time() - t
            st["sec"] += long
            st["log"].append(ap)
            if ap > st["best"]:
                st["best"], st["bad"], st["best_state"] = ap, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                st["bad"] += 1
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), st=st), ck)
            print(f"[{name}] epoch {st['ep']} 验证 AP {ap:.4f} {long:.0f}s", flush=True)
        # ---- 全量推理：验证 + 测试，分块可续
        net.load_state_dict(st["best_state"]); net.eval()
        ev = np.flatnonzero(~tr)
        part = WORK / f"part_{name}.npy"
        P = np.load(part) if part.exists() else np.full(len(ev), np.nan, "float32")
        k, step, t = st["done"], 8192, time.time()
        with torch.no_grad():
            while k < len(ev):
                P[k:k + step] = fwd(ev[k:k + step]).numpy()
                k += step
                if time.time() - T0 > budget and k < len(ev):
                    st["done"], st["infer"] = k, st["infer"] + time.time() - t
                    np.save(part, P); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), st=st), ck)
                    print("PAUSE 推理", name, f"{k/len(ev):.0%}"); sys.exit(3)
        out = np.full(len(q), np.nan, "float32")
        out[ev] = 1 / (1 + np.exp(-P))
        np.save(fp, out)
        torch.save(dict(state=st["best_state"], n_dec=X.shape[1], graph=graph, att=att, window=cw), WORK / f"model_{name}.pt")
        json.dump(dict(model=name, features=X.shape[1], params=int(sum(v.numel() for v in net.parameters())), epochs=st["ep"], valid_ap_by_epoch=st["log"], graph_window_h=cw, train_seconds=round(st["sec"], 1), infer_us_per_row=round((st["infer"] + time.time() - t) / len(ev) * 1e6, 1), peak_rss_mb=round(psutil.Process().memory_info().rss / 1e6)), open(WORK / f"meta_{name}.json", "w"), indent=1)
        print(f"[{name}] 完成，验证最好 {st['best']:.4f}", flush=True)
        del X


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9, sys.argv[2:] or None)
