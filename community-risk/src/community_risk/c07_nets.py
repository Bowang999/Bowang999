# -*- coding: utf-8 -*-
"""第二轮神经网络：分段线性数值编码 + 分关系图网络。CPU/GPU 都能跑。"""
import copy
from torch.utils.checkpoint import checkpoint
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score as AP
from cm_lib import *

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def ple_bins(X, tr, nb):
    """分位点只用训练节点估计。返回每个特征的边界。"""
    return [np.unique(np.quantile(X[tr, j][~np.isnan(X[tr, j])], np.linspace(0, 1, nb + 1))) for j in range(X.shape[1])]


def ple(X, bins):
    """分段线性编码：值落在第几段、走到段内哪里。让网络能像树一样按阈值切分。
    只存“段号 + 段内位置”，不展开成 0/1 大矩阵（与展开后再乘权重完全等价，见单元测试）。缺失记为第 0 段位置 0。"""
    I, R = np.zeros(X.shape, np.int32), np.zeros(X.shape, np.float32)
    for j, b in enumerate(bins):
        if len(b) < 2: continue
        x = np.where(np.isnan(X[:, j]), b[0], X[:, j]); i = np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(b) - 2); I[:, j] = i; R[:, j] = np.clip((x - b[i]) / np.maximum(b[i + 1] - b[i], 1e-9), 0, 1)
    return torch.from_numpy(I).long().to(DEV), torch.from_numpy(R).to(DEV), max(max(len(b) - 1 for b in bins), 1)


class Enc(nn.Module):
    """每个特征：走过的各段权重累加 + 当前段按位置取一部分，再加偏置。"""
    def __init__(self, nf, nb, de, h, drop):
        super().__init__(); self.w = nn.Parameter(torch.randn(nf, nb, de) * (1 / nb ** .5)); self.b = nn.Parameter(torch.zeros(nf, de)); self.o = nn.Linear(nf * de, h); self.d = nn.Dropout(drop); self.register_buffer("f", torch.arange(nf))
    def part(self, i, r, a, b):
        w = self.w[a:b]; c = torch.cumsum(w, 1) - w; f = self.f[:b - a]; x = self.d(F.relu(c[f, i] + r[..., None] * w[f, i] + self.b[a:b]).flatten(1)); d = self.w.shape[2]; return x @ self.o.weight[:, a * d:b * d].T
    def forward(self, z):
        """每 16 个特征一块算完就求和；训练时用重算换显存，特征多时也放得下，结果与一次算完相同。"""
        i, r = z; o = self.o.bias
        for a in range(0, i.shape[1], 16): b = min(a + 16, i.shape[1]); q = (i[:, a:b], r[:, a:b], a, b); o = o + (checkpoint(self.part, *q, use_reentrant=False) if self.training else self.part(*q))
        return o


class GNN(nn.Module):
    """每层：自身变换 + 各关系（邻居均值、自身−邻居均值）变换，残差，层归一；最后拼接各层。rel 为空时就是 MLP。"""
    def __init__(self, nf, nb, c, rel):
        super().__init__(); h, L = c["h"], c["layers"]; self.rel, self.drop = rel, c["drop"]; self.e = Enc(nf, nb, c["de"], h, c["drop"]); self.s = nn.ModuleList(nn.Linear(h, h) for _ in range(L)); self.a = nn.ModuleList(nn.ModuleDict({r: nn.Linear(2 * h, h, bias=False) for r in rel}) for _ in range(L)); self.n = nn.ModuleList(nn.LayerNorm(h) for _ in range(L)); self.o = nn.Sequential(nn.Linear(h * (L + 1), h), nn.ReLU(), nn.Dropout(c["drop"]), nn.Linear(h, 1))
    def forward(self, z, P):
        x = F.relu(self.e(z)); H = [x]
        for s, a, n in zip(self.s, self.a, self.n):
            m = s(x)
            for r in self.rel: q = torch.sparse.mm(P[r], x); m = m + a[r](torch.cat([q, x - q], 1))
            x = x + F.dropout(F.relu(n(m)), self.drop, self.training); H.append(x)
        return self.o(torch.cat(H, 1)).squeeze(1)


def adj(A):
    d = np.asarray(A.sum(1)).ravel(); M = (sp.diags(1 / np.maximum(d, 1)) @ A).tocsr().astype(np.float32); return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)), torch.from_numpy(M.data), M.shape).to(DEV)


def train(X, y, p, P, rel, c, seed, max_ep=20000, patience=30, every=10):
    """全图训练，每 10 轮看一次开发集 AP：连续 10 次不升就回到最好参数并把学习率乘 0.3，连续 30 次（300 轮）不升才停。返回 (开发AP, 全部节点分数, 最佳轮, 是否碰到轮数上限)。"""
    torch.manual_seed(seed); tr = np.flatnonzero(p == 0); dv = p == 1; *Z, nb = ple(X, ple_bins(X, tr, c["bins"])); net = GNN(X.shape[1], nb, c, rel).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"]); f = 1.; t = torch.from_numpy(tr).to(DEV); Y = torch.from_numpy(y.astype(np.float32)).to(DEV); best = (-1, None, 0); bad = 0; Zt = None if rel else (Z[0][t], Z[1][t])
    for ep in range(1, max_ep + 1):
        net.train()
        for q in opt.param_groups: q["lr"] = c["lr"] * f * min(1, ep / 20)
        l = F.binary_cross_entropy_with_logits(net(Z, P)[t] if rel else net(Zt, None), Y[t]); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step()
        if ep % every == 0:
            net.eval()
            with torch.no_grad(): s = torch.sigmoid(net(Z, P)).float().cpu().numpy()
            a = AP(y[dv], s[dv])
            if a > best[0]: best = (float(a), s, ep, {k: v.detach().clone() for k, v in net.state_dict().items()}); bad = 0
            else:
                bad += 1
                if bad % 10 == 0: f *= .3; net.load_state_dict(best[3])
            if bad >= patience: break
    return best[0], best[1], best[2], int(bad < patience)


def sample(r, rel):
    """随机搜索空间。"""
    return {"h": int(r.choice([64, 128, 192, 256])), "layers": int(r.choice([1, 2, 3])), "de": int(r.choice([8, 16, 24])), "bins": int(r.choice([32, 64, 128, 256])), "drop": float(r.choice([0., .1, .2, .3, .5])), "lr": float(10 ** r.uniform(-3, -1.7)), "wd": float(10 ** r.uniform(-5, -1.5))}
