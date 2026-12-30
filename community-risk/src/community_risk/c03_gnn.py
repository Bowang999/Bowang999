# -*- coding: utf-8 -*-
"""分关系 GraphSAGE（均值聚合，自身与各关系邻居分开变换）与同尺度无图 MLP。全图稀疏乘，不采样。"""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from cm_lib import *


class Net(nn.Module):
    def __init__(self, d, h, rel, layers=2, drop=.3):
        super().__init__(); self.rel, self.drop = rel, drop; self.inp = nn.Linear(d, h); self.self_ = nn.ModuleList(nn.Linear(h, h) for _ in range(layers)); self.nb = nn.ModuleList(nn.ModuleDict({r: nn.Linear(h, h, bias=False) for r in rel}) for _ in range(layers)); self.nm = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers)); self.out = nn.Linear(h * (layers + 1), 1)

    def forward(self, x, P, xn=None):
        h = F.relu(self.inp(x)); hs = [h]; g = h if xn is None else F.relu(self.inp(xn))
        for k, (s, nb, nm) in enumerate(zip(self.self_, self.nb, self.nm)):
            z = s(h)
            for r in self.rel: z = z + nb[r](torch.sparse.mm(P[r], g if k == 0 else h))
            h = F.dropout(F.relu(nm(z)), self.drop, self.training); hs.append(h)
        return self.out(torch.cat(hs, 1)).squeeze(1)   # 拼接各层，减轻过度平滑


def norm(A):
    d = np.asarray(A.sum(1)).ravel(); M = (sp.diags(1 / np.maximum(d, 1)) @ A).tocsr().astype(np.float32); return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)), torch.from_numpy(M.data), M.shape)


def train(X, y, p, A, rel, g, seed, shuffle=False, layers=2):
    from sklearn.metrics import average_precision_score as ap
    torch.manual_seed(seed); mu, sd = X[p == 0].mean(0), X[p == 0].std(0) + 1e-6; Z = torch.from_numpy(((X - mu) / sd).astype(np.float32)); xn = Z[torch.from_numpy(np.random.default_rng(7).permutation(len(X)))] if shuffle else None
    P = {r: norm(A[r]) for r in rel}; net = Net(X.shape[1], g["hidden"], rel, layers, g["dropout"]); opt = torch.optim.Adam(net.parameters(), lr=g["lr"], weight_decay=g["wd"]); tr = torch.from_numpy(np.flatnonzero(p == 0)); Y = torch.from_numpy(y.astype(np.float32)); best = (-1, None, 0); bad = 0
    for ep in range(1, g["epochs"] + 1):
        net.train(); l = F.binary_cross_entropy_with_logits(net(Z, P, xn)[tr], Y[tr]); opt.zero_grad(); l.backward(); opt.step()
        if ep % g["eval_every"] == 0:
            net.eval()
            with torch.no_grad(): s = torch.sigmoid(net(Z, P, xn)).numpy()
            a = ap(y[p == 1], s[p == 1])
            if a > best[0]: best = (a, s, ep); bad = 0
            else: bad += 1
            if bad >= g["patience"]: break
    return best


def main(cfgp):
    t0 = time.time(); c = Ctx(cfgp); g = c.cfg["gnn"]; X, y, A, _ = load(); u, _e = users(A["rur"]); al = ("rur", "rsr", "rtr"); rows, pred = [], {}
    V = {"MLP(无图)": ((), {}), "SAGE 三种关系": (al, {}), "SAGE 1层": (al, {"layers": 1}), "SAGE 去掉同用户": (("rsr", "rtr"), {}), "SAGE 去掉同商家同星级": (("rur", "rtr"), {}), "SAGE 去掉同商家同月": (("rur", "rsr"), {}), "SAGE 打乱邻居属性": (al, {"shuffle": True, "layers": 1})}
    for mode in ("用户隔离", "严格", "随机"):
        for seed in g["split_seeds"]:
            p = split(y, c.cfg["ratio"], seed, None if mode == "随机" else u); G = A if mode != "严格" else {k: restrict(M, p == 0) for k, M in A.items()}
            for nm, (rel, kw) in V.items():
                if mode != "用户隔离" and nm not in ("MLP(无图)", "SAGE 三种关系"): continue
                t = time.time(); a, s, ep = train(X, y, p, G, rel, g, seed, **kw); te = p == 2; rows.append({"设定": mode, "种子": seed, "模型": nm, "最佳轮": ep, "秒": round(time.time() - t), "开发AP": a, **full(y[te], s[te], c.cfg["k_rates"])}); pred[f"{mode}|{seed}|{nm}"] = s.astype(np.float32); print(mode, seed, nm, ep, round(a, 4), round(rows[-1]["AP"], 4), rows[-1]["命中@1%"], f"{time.time()-t0:.0f}s", flush=True)
            c.csv("03_gnn_all.csv", rows); np.savez(c.cache / "pred_gnn.npz", **pred)
    R = pd.DataFrame(rows); num = ["AP", "AUC"] + [f"{a}@{r:.0%}" for r in c.cfg["k_rates"] for a in ("命中", "精确率", "召回")]; S = R.groupby(["设定", "模型"], sort=False)[num].agg(["mean", "std"]); S.columns = [f"{a}_{'均值' if b == 'mean' else '标准差'}" for a, b in S.columns]; c.csv("03_gnn_summary.csv", S.reset_index()); print(S[["AP_均值", "AP_标准差", "命中@1%_均值", "召回@5%_均值"]].round(4).to_string()); c.time("c03 图网络", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
