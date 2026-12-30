# -*- coding: utf-8 -*-
"""补充消融（事后诊断，看过主结果后才加，不用于选模型）：
去掉手工的用户×作者、用户×标签偏好特征后，序列网络还有没有增量？用来解释主实验里序列为什么没用。"""
import time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from common import Ctx, Step, parse
from s01_data import load
from features import BASE, CTX, Store, user_day_seq
from metrics import paired_boot, user_auc
from s03_rank import DIN, feats, predict_nn, report
import tower as tw

DROP = ("tag", "tab", "ua_exp", "ua_pos", "ua_rate", "ut_exp", "ut_rate", "uv_exp")


def main(ctx):
    cfg = ctx.cfg; c = cfg["rank"]; dc = c["din"]; S, R, V, nu = load(ctx); rng = np.random.default_rng(cfg["seed"]); ST = Store(S["u"], S["v"], S["day"], S["y"], V, nu); t = time.time()
    def rows(rg, cap=None):
        i = np.flatnonzero((S["day"] >= rg[0]) & (S["day"] <= rg[1])); return i if cap is None or len(i) <= cap else np.sort(rng.choice(i, cap, replace=False))
    tr, va, te = rows(cfg["rank_fit_days"], c["max_fit_rows"]), rows(cfg["valid_days"], c["max_valid_rows"]), rows(cfg["test_days"]); names = BASE + CTX; X = [feats(ST, S, i) for i in (tr, va, te)]; del ST; keep = [i for i, n in enumerate(names) if n not in DROP]; mu, sd = X[0][:, keep].mean(0), X[0][:, keep].std(0) + 1e-6
    Z = [torch.from_numpy(((x[:, keep] - mu) / sd).clip(-6, 6).astype(np.float32)) for x in X]; B = [torch.from_numpy(x[:, names.index("tab")].astype(np.int64).clip(0, 15)) for x in X]; del X; Y = torch.from_numpy(S["y"][tr].astype(np.float32)); d0 = cfg["rank_fit_days"][0]; seq = user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, list(range(d0, cfg["test_days"][1] + 1)), dc["hist_len"]); voc = tw.Vocab(S["v"][S["day"] <= cfg["train_days"][1]], V, 5, 5); out, P = [], {}
    for mode, nm in (("none", "无序列"), ("mean", "均值池化"), ("din", "DIN注意力")):
        ps = []
        for s_ in dc["seeds"][:2]:
            torch.manual_seed(s_); net = DIN(voc.n, len(keep), dc["dim"], mode); opt = torch.optim.Adam(net.parameters(), lr=dc["lr"]); pm = np.random.default_rng(s_).permutation(len(tr))
            for s in range(0, len(tr), dc["batch"]): j = pm[s:s + dc["batch"]]; i = tr[j]; tj = torch.from_numpy(j); h = torch.from_numpy(seq[S["day"][i] - d0, S["u"][i]]).long(); l = F.binary_cross_entropy_with_logits(net(Z[0][tj], B[0][tj], voc.T[torch.from_numpy(S["v"][i]).long()], voc.TP[h], (h > 0).float()), Y[tj]); opt.zero_grad(); l.backward(); opt.step()
            ps.append(predict_nn(net, Z[2], B[2], voc, S, te, seq, d0)); out.append({"特征": "去掉用户作者/标签偏好", **report(f"{nm}#种子{s_}", S["u"][te], S["y"][te], ps[-1])}); print(nm, s_, round(out[-1]["GAUC"], 4), f"{time.time()-t:.0f}s", flush=True)
        P[nm] = np.mean(ps, 0); out.append({"特征": "去掉用户作者/标签偏好", **report(f"{nm}(2种子平均)", S["u"][te], S["y"][te], P[nm])})
    ctx.csv("03b_why_no_gain.csv", out); ua = {k: user_auc(S["u"][te], S["y"][te], p) for k, p in P.items()}; bt = []
    for a, b in (("均值池化", "无序列"), ("DIN注意力", "均值池化")): m, lo, hi = paired_boot(ua[a][1] - ua[b][1], ua[a][2], cfg["bootstrap"]); bt.append({"方案": a, "对照": b, "GAUC差": m, "95%下": lo, "95%上": hi})
    print(ctx.csv("03b_bootstrap.csv", bt).round(4).to_string())


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "03b 序列为何无增量"): main(ctx)
