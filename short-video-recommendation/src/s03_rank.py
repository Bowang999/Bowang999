# -*- coding: utf-8 -*-
"""第 3 步：曝光排序。标签=正反馈 is_click（双列点击 / 单列有效播放，统一称正反馈，不称 CTR）。
同一批训练行、验证行、测试行，比较：全局/用户常数、LR、LightGBM、无序列网络、均值池化、DIN 注意力。"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import Ctx, Step, parse
from s01_data import load
from features import BASE, CTX, Store, user_day_seq
from metrics import auc, ece, gauc, logloss, paired_boot, user_auc
import tower as tw

NOCTX = BASE


def feats(ST, D, idx, ctx=True, chunk=500000):
    out = []
    for s in range(0, len(idx), chunk):
        i = idx[s:s + chunk]; X = ST.base(D["u"][i], D["v"][i], D["day"][i])
        if ctx: X = np.column_stack([X, D["tab"][i].astype(np.float32), D["hour"][i].astype(np.float32)])
        out.append(X)
    return np.vstack(out)


class DIN(nn.Module):
    """mode: none=不用序列；mean=均值池化；din=候选相关注意力。三者输入行和稠密特征完全一致。"""
    def __init__(self, n, nd, dim, mode):
        super().__init__(); self.mode = mode; self.v, self.a, self.t = (nn.Embedding(k, dim) for k in n); self.tab = nn.Embedding(16, 8)
        for e in (self.v, self.a, self.t): nn.init.normal_(e.weight, std=0.02)
        e = dim * 3; self.att = nn.Sequential(nn.Linear(e * 4, 32), nn.ReLU(), nn.Linear(32, 1))
        self.mlp = nn.Sequential(nn.Linear(nd + 8 + e + (e * 2 if mode != "none" else 0), 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def emb(self, f): return torch.cat([self.v(f[..., 0].long()), self.a(f[..., 1].long()), self.t(f[..., 2].long())], -1)

    def pool(self, q, h, mask):
        """q [B,E], h [B,L,E], mask [B,L]（1=真实历史，0=填充）。填充位不影响结果；空历史返回 0 向量。"""
        if self.mode == "mean": return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        Q = q[:, None].expand_as(h); w = self.att(torch.cat([Q, h, Q - h, Q * h], -1)).squeeze(-1).masked_fill(mask == 0, -1e9)
        w = torch.softmax(w, 1) * mask; return (w[..., None] * h).sum(1)

    def forward(self, x, tab, f, fh, mask):
        q = self.emb(f); z = [x, self.tab(tab), q]
        if self.mode != "none": p = self.pool(q, self.emb(fh) * mask[..., None], mask); z += [p, p * q]
        return self.mlp(torch.cat(z, -1)).squeeze(-1)


def predict_nn(net, X, tab, voc, D, idx, seq, dayoff, bs=16384):
    out = []; net.eval()
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            i = idx[s:s + bs]; h = torch.from_numpy(seq[D["day"][i] - dayoff, D["u"][i]]).long()
            out.append(torch.sigmoid(net(X[s:s + bs], tab[s:s + bs], voc.T[torch.from_numpy(D["v"][i]).long()], voc.TP[h], (h > 0).float())).numpy())
    return np.concatenate(out)


def report(name, u, y, p):
    g, nu, cov = gauc(u, y, p); return {"模型": name, "行数": len(y), "正反馈率": float(np.mean(y)), "LogLoss": logloss(y, p), "AUC": auc(y, p), "GAUC": g, "ECE": ece(y, p), "预测均值": float(np.mean(p)), "GAUC有效用户": nu, "有效曝光占比": cov}


def main(ctx):
    cfg = ctx.cfg; c = cfg["rank"]; S, R, V, nu = load(ctx); rng = np.random.default_rng(cfg["seed"])
    t = time.time(); ST = Store(S["u"], S["v"], S["day"], S["y"], V, nu); print(f"  累计表 {time.time()-t:.0f}s", flush=True)
    def rows(rg, cap=None):
        i = np.flatnonzero((S["day"] >= rg[0]) & (S["day"] <= rg[1])); return i if cap is None or len(i) <= cap else np.sort(rng.choice(i, cap, replace=False))
    tr, va, te = rows(cfg["rank_fit_days"], c["max_fit_rows"]), rows(cfg["valid_days"], c["max_valid_rows"]), rows(cfg["test_days"])
    rt = np.flatnonzero((R["day"] >= cfg["test_days"][0]) & (R["day"] <= cfg["test_days"][1]))
    Xtr, Xva, Xte, Xrt = feats(ST, S, tr), feats(ST, S, va), feats(ST, S, te), feats(ST, R, rt); ytr, yva, yte = S["y"][tr], S["y"][va], S["y"][te]; ute = S["u"][te]
    print(f"  训练 {len(tr)} 验证 {len(va)} 测试 {len(te)} 随机 {len(rt)} 特征 {Xtr.shape[1]} 列 {time.time()-t:.0f}s", flush=True)
    names = BASE + CTX; P, PR, PV = {}, {}, {}; info = {"行数": {"训练": len(tr), "验证": len(va), "测试": len(te)}, "训练行为均匀抽样，未做负采样，无需先验修正": True}
    P["全局常数"], PR["全局常数"], PV["全局常数"] = [np.full(len(x), ytr.mean()) for x in (te, rt, va)]
    j = names.index("u_rate3"); P["用户近3日正反馈率"], PR["用户近3日正反馈率"], PV["用户近3日正反馈率"] = Xte[:, j], Xrt[:, j], Xva[:, j]
    # LR：类别量 one-hot 只取 tab，其余标准化
    oh = lambda X: np.hstack([np.delete(X, [names.index("tab"), names.index("tag")], 1), np.eye(16, dtype=np.float32)[X[:, names.index("tab")].astype(int).clip(0, 15)]])
    sc = StandardScaler().fit(oh(Xtr)); best = None
    for C in (0.01, 1.0):
        m = LogisticRegression(C=C, max_iter=300).fit(sc.transform(oh(Xtr[:500000])), ytr[:500000]); l = logloss(yva, m.predict_proba(sc.transform(oh(Xva)))[:, 1])
        if best is None or l < best[0]: best = (l, C, m)
    f = lambda X: np.concatenate([best[2].predict_proba(sc.transform(oh(X[s:s + 500000])))[:, 1] for s in range(0, len(X), 500000)]) if len(X) else np.zeros(0)
    P["LR"], PR["LR"], PV["LR"] = f(Xte), f(Xrt), f(Xva); info["LR_C"] = best[1]; print(f"  LR {time.time()-t:.0f}s", flush=True)
    # LightGBM：逐步加特征组
    U = ["u_exp", "u_rate", "u_exp3", "u_rate3", "dur_s", "is_ad", "age", "global_rate"]
    G = {"LGB-用户统计+静态": U, "LGB-再加视频作者热度": U + ["v_exp", "v_pos", "v_rate", "v_exp3", "a_exp", "a_rate", "t_rate", "tag"], "LGB-再加用户作者标签偏好(可部署版)": BASE, "LGB-全部(含场景与小时)": names}
    imp = {}
    for k, cols in G.items():
        ix = [names.index(x) for x in cols]; cat = [i for i, x in enumerate(cols) if x in ("tag", "tab")]
        d1 = lgb.Dataset(Xtr[:, ix], ytr, categorical_feature=cat, free_raw_data=True); d2 = lgb.Dataset(Xva[:, ix], yva, reference=d1)
        m = lgb.train({**c["lgb"], "objective": "binary", "metric": "binary_logloss", "verbose": -1, "seed": cfg["seed"], "deterministic": True, "num_threads": 0}, d1, c["lgb_rounds"], [d2], callbacks=[lgb.early_stopping(30, verbose=False)])
        P[k], PR[k], PV[k] = m.predict(Xte[:, ix]), (m.predict(Xrt[:, ix]) if len(rt) else np.zeros(0)), m.predict(Xva[:, ix]); info[k + "_轮数"] = m.best_iteration
        imp[k] = dict(zip(cols, m.feature_importance("gain").round(1))); print(f"  {k} 轮数 {m.best_iteration} {time.time()-t:.0f}s", flush=True)
        if "可部署" in k: m.save_model(str(ctx.cache / "ranker_deploy.txt"))
    del d1, d2
    ctx.csv("03_importance.csv", [{"模型": k, "特征": a, "增益": b} for k, d in imp.items() for a, b in d.items()])
    # 序列网络
    voc = tw.Vocab(S["v"][S["day"] <= cfg["train_days"][1]], V, 5, 5); dc = c["din"]; d0 = cfg["rank_fit_days"][0]
    seq = user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, list(range(d0, cfg["test_days"][1] + 1)), dc["hist_len"])
    keep = [i for i, x in enumerate(names) if x not in ("tag", "tab")]; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0) + 1e-6
    nz = lambda X: torch.from_numpy(((X[:, keep] - mu) / sd).clip(-6, 6).astype(np.float32)); tb = lambda X: torch.from_numpy(X[:, names.index("tab")].astype(np.int64).clip(0, 15))
    Ztr, Zva, Zte, Zrt, Btr, Bva, Bte, Brt = nz(Xtr), nz(Xva), nz(Xte), nz(Xrt), tb(Xtr), tb(Xva), tb(Xte), tb(Xrt); del Xtr, Xte
    Y = torch.from_numpy(ytr.astype(np.float32)); hist = []
    for mode, nm in (("none", "网络-无序列"), ("mean", "网络-均值池化"), ("din", "网络-DIN注意力")):
        ps, pr, pv = [], [], []
        for sd_ in dc["seeds"]:
            torch.manual_seed(sd_); net = DIN(voc.n, len(keep), dc["dim"], mode); opt = torch.optim.Adam(net.parameters(), lr=dc["lr"]); bl = None; g = np.random.default_rng(sd_)
            for ep in range(dc["epochs"]):
                net.train(); pm = g.permutation(len(tr))
                for s in range(0, len(tr), dc["batch"]):
                    j = pm[s:s + dc["batch"]]; i = tr[j]; tj = torch.from_numpy(j); h = torch.from_numpy(seq[S["day"][i] - d0, S["u"][i]]).long()
                    loss = F.binary_cross_entropy_with_logits(net(Ztr[tj], Btr[tj], voc.T[torch.from_numpy(S["v"][i]).long()], voc.TP[h], (h > 0).float()), Y[tj]); opt.zero_grad(); loss.backward(); opt.step()
                p = predict_nn(net, Zva, Bva, voc, S, va, seq, d0); l = logloss(yva, p); hist.append({"模型": nm, "种子": sd_, "轮": ep + 1, "验证LogLoss": l, "验证AUC": auc(yva, p)}); print("  ", hist[-1], f"{time.time()-t:.0f}s", flush=True)
                if bl is None or l < bl[0]: bl = (l, {k: v.clone() for k, v in net.state_dict().items()}, p)
            net.load_state_dict(bl[1]); ps.append(predict_nn(net, Zte, Bte, voc, S, te, seq, d0)); pr.append(predict_nn(net, Zrt, Brt, voc, R, rt, seq, d0) if len(rt) else np.zeros(0)); pv.append(bl[2])
        for q, (a, b, e) in enumerate(zip(ps, pr, pv)): P[f"{nm}#种子{dc['seeds'][q]}"], PR[f"{nm}#种子{dc['seeds'][q]}"], PV[f"{nm}#种子{dc['seeds'][q]}"] = a, b, e
        P[nm + "(3种子平均)"], PR[nm + "(3种子平均)"], PV[nm + "(3种子平均)"] = np.mean(ps, 0), np.mean(pr, 0), np.mean(pv, 0)
    ctx.csv("03_nn_curve.csv", hist)
    ctx.csv("03_rank_valid.csv", [report(k, S["u"][va], yva, p) for k, p in PV.items()])
    T = ctx.csv("03_rank_test.csv", [report(k, ute, yte, p) for k, p in P.items()]); print(T[["模型", "LogLoss", "AUC", "GAUC", "ECE"]].round(4).to_string())
    # 用户配对重采样：GAUC 差
    pair = [("LGB-再加视频作者热度", "LGB-用户统计+静态"), ("LGB-再加用户作者标签偏好(可部署版)", "LGB-再加视频作者热度"), ("LGB-全部(含场景与小时)", "LGB-再加用户作者标签偏好(可部署版)"), ("LGB-全部(含场景与小时)", "LR"),
            ("网络-均值池化(3种子平均)", "网络-无序列(3种子平均)"), ("网络-DIN注意力(3种子平均)", "网络-均值池化(3种子平均)"), ("网络-DIN注意力(3种子平均)", "LGB-全部(含场景与小时)")]
    ua = {k: user_auc(ute, yte, P[k]) for k in {x for p in pair for x in p}}; bt = []
    for a, b in pair:
        m, lo, hi = paired_boot(ua[a][1] - ua[b][1], ua[a][2], cfg["bootstrap"]); bt.append({"方案": a, "对照": b, "GAUC差": m, "95%下": lo, "95%上": hi, "用户数": int((~np.isnan(ua[a][1])).sum())})
    ctx.csv("03_rank_bootstrap.csv", bt)
    # 按历史长度切片：序列在什么人身上有用
    le = (seq[S["day"][te] - d0, ute] > 0).sum(1); sl = []
    for nm, m in (("历史<30条", le < dc["hist_len"]), ("历史满30条", le >= dc["hist_len"])):
        for k in ("LGB-全部(含场景与小时)", "网络-无序列(3种子平均)", "网络-均值池化(3种子平均)", "网络-DIN注意力(3种子平均)"):
            if m.sum() > 100: sl.append({"切片": nm, **report(k, ute[m], yte[m], P[k][m])})
    ctx.csv("03_rank_slice.csv", sl)
    b = pd.DataFrame({"y": yte, "p": P["LGB-全部(含场景与小时)"]}); b["分箱"] = pd.qcut(b.p.rank(method="first"), 10, labels=False); ctx.csv("03_calibration.csv", b.groupby("分箱").agg(预测=("p", "mean"), 实际=("y", "mean"), 行数=("y", "size")).reset_index())
    # 随机曝光诊断：同日期、同场景、同候选视频交集
    ms = np.isin(S["tab"][te], np.unique(R["tab"][rt])) & np.isin(S["v"][te], np.unique(R["v"][rt])); ks = ["全局常数", "用户近3日正反馈率", "LR", *G, "网络-无序列(3种子平均)", "网络-均值池化(3种子平均)", "网络-DIN注意力(3种子平均)"]
    cs = np.unique(S["v"][te][ms]); mr = np.isin(R["v"][rt], cs) & np.isin(R["tab"][rt], np.unique(S["tab"][te][ms])); dg = []
    for k in ks:
        dg.append({"样本": "常规曝光(测试期全部)", **report(k, ute, yte, P[k])}); dg.append({"样本": "常规曝光(与随机同场景同视频)", **report(k, ute[ms], yte[ms], P[k][ms])} if ms.any() else {"样本": "交集为空"})
        dg.append({"样本": "随机曝光(测试期全部)", **report(k, R["u"][rt], R["y"][rt], PR[k])}); dg.append({"样本": "随机曝光(视频交集)", **report(k, R["u"][rt][mr], R["y"][rt][mr], PR[k][mr])} if mr.any() else {"样本": "交集为空"})
    ctx.csv("03_random_exposure.csv", dg); ctx.save("03_info.json", info)
    np.savez(ctx.cache / "rank_test_pred.npz", u=ute, y=yte, **{f"p{i}": P[k].astype(np.float32) for i, k in enumerate(ks)}); ctx.save("03_pred_index.json", ks)


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "03 曝光排序"): main(ctx)
