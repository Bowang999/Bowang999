# -*- coding: utf-8 -*-
"""双塔召回：用户塔=历史视频向量均值（全部/最近10条）+用户ID；视频塔=视频ID+作者+标签+时长+发布天数。
批内负采样，屏蔽重复视频与同用户其他正例，logQ 修正热门偏差；向量归一化后用内积（即余弦）检索。"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from features import user_day_seq

DUR = np.array([0, 7, 11, 16, 25, 40, 60, 90, 150, 300]) * 1000.0
AGE = np.array([-9000, 0, 1, 2, 3, 5, 8, 15, 31, 91, 366])


class Vocab:
    """只用训练期（day<=train_end）建词表；低频和新视频/作者回退到 0。"""
    def __init__(self, v, V, min_v, min_a):
        c = np.bincount(v, minlength=len(V["author"])); self.vmap = np.zeros(len(c), np.int64); k = np.flatnonzero(c >= min_v); self.vmap[k] = np.arange(1, len(k) + 1)
        a = np.bincount(V["author"][v], minlength=V["author"].max() + 1); am = np.zeros(len(a), np.int64); k2 = np.flatnonzero(a >= min_a); am[k2] = np.arange(1, len(k2) + 1)
        self.amap = am[V["author"]]; self.tag = V["tag"].astype(np.int64); self.dur = np.digitize(V["dur"], DUR); self.up = V["upload"]
        self.n = (len(k) + 1, len(k2) + 1, int(self.tag.max()) + 1)
        # 历史序列里 0 是空位，视频编号整体 +1
        self.T = torch.from_numpy(np.stack([self.vmap, self.amap, self.tag, self.dur], 1).astype(np.int32))
        self.TP = torch.cat([torch.zeros(1, 4, dtype=torch.int32), self.T])


class Tower(nn.Module):
    def __init__(self, n, nu, dim, content=True, use_id=True):
        super().__init__(); self.content, self.use_id = content, use_id
        E = lambda m: nn.Embedding(m, dim, sparse=True)
        self.v, self.a, self.t, self.d, self.g, self.u = E(n[0]), E(n[1]), E(n[2]), E(12), E(13), E(nu)
        for e in (self.v, self.a, self.t, self.d, self.g, self.u): nn.init.normal_(e.weight, std=0.05)
        self.im = nn.Sequential(nn.Linear(dim * 2, 64), nn.ReLU(), nn.Linear(64, dim)); self.um = nn.Sequential(nn.Linear(dim * 3, 64), nn.ReLU(), nn.Linear(64, dim))

    def raw(self, f):
        x = 0
        if self.use_id: x = x + self.v(f[..., 0].long())
        if self.content: x = x + self.a(f[..., 1].long()) + self.t(f[..., 2].long()) + self.d(f[..., 3].long())
        return x

    def item(self, f, age):
        x = self.raw(f); g = self.g(age.long()) if self.content else torch.zeros_like(x)
        return F.normalize(x + self.im(torch.cat([x, g], -1)), dim=-1)

    def user(self, u, hist, mask):
        x = self.raw(hist) * mask[..., None]; L = x.shape[1]; r = min(10, L)
        m = x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1); s = x[:, -r:].sum(1) / mask[:, -r:].sum(1, keepdim=True).clamp(min=1)
        return F.normalize(m + self.um(torch.cat([m, s, self.u(u)], -1)), dim=-1)


def age_bucket(voc, v, day): return np.digitize(np.where(voc.up[v] < -9000, -9999, day - voc.up[v]), AGE)


def train(S, V, voc, nu, c, seed, content, use_id=True, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); a, b = c["fit_days"]; days = list(range(a, b + 1))
    hist = torch.from_numpy(user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, days, c["hist_len"]))
    m = (S["day"] >= a) & (S["day"] <= b) & (S["y"] > 0); u, v, d = S["u"][m].astype(np.int64), S["v"][m].astype(np.int64), S["day"][m].astype(np.int64)
    if len(u) > c["max_pos"]: j = np.sort(rng.choice(len(u), c["max_pos"], replace=False)); u, v, d = u[j], v[j], d[j]
    q = np.bincount(v, minlength=len(V["author"])) / len(v); logq = torch.from_numpy(np.log(np.maximum(q[v], 1e-12)).astype(np.float32))
    age = torch.from_numpy(age_bucket(voc, v, d)); U, VV, DD = map(torch.from_numpy, (u, v, d))
    net = Tower(voc.n, nu, c["dim"], content, use_id); emb = [p for n, p in net.named_parameters() if n.split(".")[0] in "vatdgu" and len(n.split(".")[0]) == 1]
    ids = {id(p) for p in emb}; o1 = torch.optim.SparseAdam(emb, lr=c["lr"]); o2 = torch.optim.Adam([p for p in net.parameters() if id(p) not in ids], lr=c["lr"])
    curve = []
    for ep in range(c["epochs"]):
        perm = torch.from_numpy(rng.permutation(len(u))); tot = n = 0
        for s in range(0, len(u) - c["batch"] + 1, c["batch"]):
            j = perm[s:s + c["batch"]]; h = hist[DD[j] - a, U[j]].long(); hu = net.user(U[j], voc.TP[h], (h > 0).float()); it = net.item(voc.T[VV[j]], age[j])
            lg = hu @ it.T / c["tau"]
            if c["logq"]: lg = lg - logq[j][None]
            same = (VV[j][:, None] == VV[j][None]) | (U[j][:, None] == U[j][None]); same.fill_diagonal_(False)   # 重复视频、同用户正例不当负例
            loss = F.cross_entropy(lg.masked_fill(same, -1e9), torch.arange(len(j)))
            o1.zero_grad(); o2.zero_grad(); loss.backward(); o1.step(); o2.step(); tot += loss.item(); n += 1
        curve.append(tot / max(n, 1)); log(f"  双塔 content={content} epoch {ep+1} loss={curve[-1]:.4f} 样本={len(u)}")
    return net.eval(), curve


@torch.no_grad()
def search(net, voc, H, users, seq, n, min_exp=1, chunk=25):
    """精确检索：对候选池全部视频分块算内积取 Top N（已看过滤后）。"""
    P = H.pool[H.exp[H.pool] >= min_exp]; I = torch.cat([net.item(voc.T[torch.from_numpy(P[s:s + 200000])], torch.from_numpy(age_bucket(voc, P[s:s + 200000], H.d))) for s in range(0, len(P), 200000)])
    h = torch.from_numpy(seq[users]).long(); Q = net.user(torch.as_tensor(np.asarray(users, np.int64)), voc.TP[h], (h > 0).float())
    pos = np.full(H.nv, -1, np.int64); pos[P] = np.arange(len(P)); sk = H.seen; A, B = [], []
    for s in range(0, len(users), chunk):
        sc = Q[s:s + chunk] @ I.T
        for i, u in enumerate(users[s:s + chunk]):
            a, b = np.searchsorted(sk, [int(u) * H.nv, (int(u) + 1) * H.nv]); z = pos[sk[a:b] % H.nv]; sc[i, torch.from_numpy(z[z >= 0])] = -9
        k = min(n, len(P)); x, j = sc.topk(k, 1); ids = P[j.numpy()]; ids = np.where(x.numpy() <= -8, -1, ids)
        if k < n: ids = np.pad(ids, ((0, 0), (0, n - k)), constant_values=-1); x = F.pad(x, (0, n - k), value=-9.)
        A.append(ids); B.append(x.numpy())
    return np.vstack(A), np.vstack(B), Q, I, P
