# -*- coding: utf-8 -*-
"""第 2 步：四路召回。验证期选参数和融合权重，冻结后在测试期每天零点更新历史评估。"""
import itertools, time
import numpy as np, pandas as pd, torch
from common import Ctx, Step, parse
from s01_data import load
from features import user_day_seq
import recall as rc, tower as tw
from metrics import paired_boot

ROUTES = ["热门", "ItemCF", "作者", "双塔"]


def day_lists(H, users, S, cfg, p, nets, voc, N, seq):
    L = {"热门": rc.popular(H, users, N, p["pop_window"])[0],
         "ItemCF": rc.itemcf(H, users, N, p["cf_alpha"], p["cf_half_life"], cfg["recall"]["cf_hist_len"], p["cf_min_pos"])[0],
         "作者": rc.author_route(H, users, N, p["author_half_life"])[0]}
    for k, net in nets.items(): L[k] = tw.search(net, voc, H, users, seq, N, p["tower_min_exp"])[0]
    return L


def main(ctx):
    cfg = ctx.cfg; c = cfg["recall"]; S, R, V, nu = load(ctx); users = np.arange(nu); N = 200; ks = c["k_list"]; tr_end = cfg["train_days"][1]
    m = S["day"] <= tr_end; voc = tw.Vocab(S["v"][m], V, cfg["tower"]["min_video_freq"], cfg["tower"]["min_author_freq"])
    nets, curves = {}, {}
    for name, ct, ui in (("双塔", True, True), ("双塔-仅ID", False, True), ("双塔-仅内容", True, False)):
        t = time.time(); nets[name], curves[name] = tw.train(S, V, voc, nu, cfg["tower"], cfg["seed"], ct, ui); print(f"  {name} 训练 {time.time()-t:.0f}s", flush=True)
        torch.save(nets[name].state_dict(), ctx.cache / f"tower_{list(nets).index(name)}.pt")
    ctx.save("02_tower_curve.json", {"loss": curves, "词表(视频,作者,标签)": voc.n})
    vd, td = c["tune_days"], list(range(cfg["test_days"][0], cfg["test_days"][1] + 1)); seqs = {d: q for d, q in zip(vd + td, user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, vd + td, cfg["tower"]["hist_len"]))}
    # ---- 验证期单路调参（主指标 Recall@100）----
    tune = []; HT = {d: rc.Hist(S, V, nu, d) for d in vd}; TT = {d: rc.Targets(S, HT[d], d, users) for d in vd}
    def ev(fn):
        h = [TT[d].hits(users, fn(HT[d], d)) for d in vd]; return rc.summarize(np.vstack(h), np.concatenate([TT[d].n for d in vd]), ks)
    def grid(route, opts, fn):
        best = None
        for o in opts:
            r = ev(lambda H, d: fn(H, d, o)); tune.append({"路": route, "参数": str(o), **r}); print("  ", route, o, round(r["Recall@100"], 5), flush=True)
            if best is None or r["Recall@100"] > best[0]: best = (r["Recall@100"], o)
        return best[1]
    p = {"pop_window": grid("热门", c["pop_windows"], lambda H, d, w: rc.popular(H, users, 100, w)[0])}
    p["cf_alpha"], p["cf_half_life"], p["cf_min_pos"] = grid("ItemCF", list(itertools.product(c["cf_alpha"], c["cf_half_life"], [2, 5])), lambda H, d, o: rc.itemcf(H, users, 100, o[0], o[1], c["cf_hist_len"], o[2])[0])
    p["author_half_life"] = grid("作者", c["author_half_life"], lambda H, d, w: rc.author_route(H, users, 100, w)[0])
    p["tower_min_exp"] = grid("双塔", [1, 3, 10, 30], lambda H, d, w: tw.search(nets["双塔"], voc, H, users, seqs[d], 100, w)[0])
    ctx.csv("02_tuning.csv", tune)
    # ---- 融合权重：验证期坐标网格 ----
    LV = {d: day_lists(HT[d], users, S, cfg, p, nets, voc, N, seqs[d]) for d in vd}; fus = []; best = (-1, None)
    for w in itertools.product([0, 1, 2], repeat=4):
        g = np.gcd.reduce(w)
        if sum(w) == 0 or g == 2: continue
        W = dict(zip(ROUTES, w)); h = np.vstack([TT[d].hits(users, rc.fuse({k: LV[d][k] for k in ROUTES}, W, 100)[0]) for d in vd]); r = rc.summarize(h, np.concatenate([TT[d].n for d in vd]), ks)
        fus.append({**W, **r})
        if r["Recall@100"] > best[0] + 1e-9: best = (r["Recall@100"], W)
    p["weights"] = best[1]; ctx.csv("02_fusion_tuning.csv", fus); ctx.save("02_chosen.json", p); print("选定", p, flush=True)
    del HT
    # ---- 冻结后评估测试期 ----
    store = {}; rows = {}; meta = []
    def run(d, hd, tag):
        H = rc.Hist(S, V, nu, hd); T = rc.Targets(S, H if hd == d else rc.Hist(S, V, nu, d), d, users); L = day_lists(H, users, S, cfg, p, nets, voc, N, seqs[hd])
        F, FS = rc.fuse({k: L[k] for k in ROUTES}, p["weights"], 100); out = {k: L[k][:, :100] for k in L}; out["ItemCF+热门补位"] = rc.fill(L["ItemCF"][:, :100], L["热门"], 100); out["多路融合"] = F
        for r in ROUTES:
            if p["weights"][r] > 0 and sum(x > 0 for x in p["weights"].values()) > 1: out[f"融合去掉{r}"] = rc.fuse({k: L[k] for k in ROUTES}, {**p["weights"], r: 0}, 100)[0]
        out["等权融合"] = rc.fuse({k: L[k] for k in ROUTES}, dict.fromkeys(ROUTES, 1), 100)[0]
        return H, T, L, out, FS
    agg = {}
    for d in td:
        t = time.time(); H, T, L, out, FS = run(d, d, "daily")
        hl = np.bincount(H.pu, minlength=nu)[users]
        meta.append(pd.DataFrame({"day": d, "u": users, "目标数": T.n, "池内目标": T.n_cov, "含重复目标": T.raw_n, "历史正反馈": hl}))
        for k, l in out.items():
            agg.setdefault(k, []).append((T.hits(users, l), l))
        store[d] = {"cand": out["多路融合"], "score": FS, **{f"r_{r}": L[r][:, :100] for r in ROUTES}}
        pc_ = np.bincount(H.pv, minlength=H.nv); agg.setdefault("_pop", []).append(pc_[np.maximum(out["多路融合"], 0)])
        # 目标按流行度分桶的命中
        kk = T.keys; tp = np.where(H.exp[kk % H.nv] == 0, 0, np.digitize(H.exp[kk % H.nv], [2, 5, 20]) + 1)
        hv = {k: np.isin(kk, (users[:, None].astype(np.int64) * H.nv + l)[l >= 0]) for k, l in out.items() if k in ROUTES + ["多路融合"]}
        for b in range(5):
            rows.setdefault(b, []).append([(tp == b).sum()] + [h[tp == b].sum() for h in hv.values()])
        hn = list(hv); print(f"  测试日 {d} 池 {len(H.pool)} 用时 {time.time()-t:.0f}s", flush=True); np.savez(ctx.cache / f"cand_{d}.npz", **store[d]); poolsize = len(H.pool)
    M = pd.concat(meta, ignore_index=True); n = M.目标数.to_numpy(); res = []
    pop_r = None
    for k in [x for x in agg if x != "_pop"]:
        h = np.vstack([a for a, _ in agg[k]]); l = np.vstack([b for _, b in agg[k]]); r = {"方案": k, **rc.summarize(h, n, ks)}
        r["平均候选数"] = float((l >= 0).sum(1).mean()); r["覆盖视频数"] = int(len(np.unique(l[l >= 0]))); r["目录覆盖率"] = r["覆盖视频数"] / poolsize
        x = np.where(n > 0, h[:, :100].sum(1) / np.maximum(n, 1), np.nan)
        if k == "热门": pop_r = x
        r["_x"] = x; res.append(r)
    fx = next(r["_x"] for r in res if r["方案"] == "多路融合"); uid = M.u.to_numpy()
    um = lambda x: pd.Series(x).groupby(uid).mean().to_numpy()   # 先对用户内各天平均，再按用户重采样
    for r in res:
        x = r.pop("_x")
        a, lo, hi = paired_boot(um(x - pop_r), None, cfg["bootstrap"]); r.update({"相对热门差值": a, "差值95%下": lo, "差值95%上": hi})
        a, lo, hi = paired_boot(um(fx - x), None, cfg["bootstrap"]); r.update({"融合减本方案": a, "融合减本方案95%下": lo, "融合减本方案95%上": hi})
    ctx.csv("02_recall_test.csv", res); print(pd.DataFrame(res)[["方案", "Recall@20", "Recall@50", "Recall@100", "HitRate@100", "覆盖视频数"]].to_string())
    tot = M.sum(); ctx.save("02_coverage.json", {"用户日": len(M), "无正例用户日": int((n == 0).sum()), "无历史用户日": int((M.历史正反馈 == 0).sum()), "目标总数(去重)": int(tot.含重复目标),
        "其中此前已看过": int(tot.含重复目标 - tot.目标数), "评估目标数": int(tot.目标数), "候选池可覆盖目标": int(tot.池内目标), "可覆盖占比": tot.池内目标 / max(tot.目标数, 1), "末日候选池": poolsize})
    # 每路独有命中
    ex = []; H4 = {r: np.vstack([a for a, _ in agg[r]]) for r in ROUTES}; L4 = {r: np.vstack([b for _, b in agg[r]]) for r in ROUTES}
    q = np.arange(len(n))[:, None]; key = {r: (q * (1 << 32) + L4[r])[H4[r]] for r in ROUTES}
    for r in ROUTES:
        oth = np.concatenate([key[x] for x in ROUTES if x != r]); ex.append({"路": r, "命中@100": len(key[r]), "独有命中": int((~np.isin(key[r], oth)).sum())})
    ctx.csv("02_exclusive_hits.csv", ex)
    names = ["新视频(池外)", "曝光1次", "2-4次", "5-19次", ">=20次"]
    ctx.csv("02_by_popularity.csv", [{"流行度": names[b], "目标数": int(np.sum([x[0] for x in rows[b]])), **{h: int(np.sum([x[i + 1] for x in rows[b]])) for i, h in enumerate(hn)}} for b in range(5)])
    # 按历史长度切片
    hb = pd.qcut(M.历史正反馈.rank(method="first"), 4, labels=["最短25%", "25-50%", "50-75%", "最长25%"]); sl = []
    for b in hb.cat.categories:
        k = (hb == b).to_numpy(); row = {"历史长度": b, "历史正反馈中位数": float(M.历史正反馈[k].median()), "目标数中位": float(np.median(n[k]))}
        for r in ROUTES + ["多路融合"]: row[r] = rc.summarize(np.vstack([a for a, _ in agg[r]])[k], n[k], [100])["Recall@100"]
        sl.append(row)
    ctx.csv("02_by_history.csv", sl)
    # 历史完全冻结在测试期开始前
    fr = {}; d0 = td[0]; H, T0, L, out, _ = run(d0, d0, "frozen")
    for d in td:
        T = rc.Targets(S, rc.Hist(S, V, nu, d), d, users)
        for k in ROUTES + ["多路融合"]: fr.setdefault(k, []).append(T.hits(users, out[k]))
    ctx.csv("02_frozen_history.csv", [{"方案": k, **rc.summarize(np.vstack(v), n, ks), "每日更新历史的Recall@100": next(r["Recall@100"] for r in res if r["方案"] == k)} for k, v in fr.items()])
    # 近似检索与精确检索
    try:
        import faiss
        H = rc.Hist(S, V, nu, td[-1]); A, _, Q, I, P = tw.search(nets["双塔"], voc, H, users, seqs[td[-1]], 100, p["tower_min_exp"]); I, Q = I.numpy(), Q.numpy(); out = []
        ex_ = faiss.IndexFlatIP(I.shape[1]); ex_.add(I); t = time.time(); _, g = ex_.search(Q, 100); te = time.time() - t
        nl = int(max(16, min(1024, len(P) // 200))); iv = faiss.index_factory(I.shape[1], f"IVF{nl},Flat", faiss.METRIC_INNER_PRODUCT); iv.train(I); iv.add(I); T = rc.Targets(S, H, td[-1], users)
        for nprobe in (1, 8, 32):
            iv.nprobe = nprobe; t = time.time(); _, a = iv.search(Q, 100); ta = time.time() - t
            out.append({"nprobe": nprobe, "索引": f"IVF{nl}", "库大小": len(P), "近似命中精确Top100比例": float(np.mean([len(np.intersect1d(x, y)) / 100 for x, y in zip(a, g)])), "近似未来命中数(未过滤已看)": int(T.hits(users, np.where(a >= 0, P[a], -1)).sum()), "精确未来命中数(未过滤已看)": int(T.hits(users, P[g]).sum()), "近似秒": round(ta, 3), "精确秒": round(te, 3)})
        ctx.csv("02_ann.csv", out)
    except ImportError: print("未安装 faiss，跳过近似检索")


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "02 多路召回"): main(ctx)
