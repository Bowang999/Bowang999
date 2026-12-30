# -*- coding: utf-8 -*-
"""（1%、2%、5% 为协议预算；10%、15% 是看到低预算触顶后追加的。）
同预算对照：净增加条数、按用户簇重采样、分层、独有命中与新误伤、审核队列与匿名局部图。"""
import sys, time
import numpy as np, pandas as pd
from cm_lib import *

BASE, BEST = "LGB 原始32维", "LGB +度数+邻域属性"


def top(p, k): m = np.zeros(len(p), bool); m[order(p)[:k]] = True; return m


def main(cfgp):
    t0 = time.time(); c = Ctx(cfgp); cfg = c.cfg; KR = cfg["k_rates"] + [.10, .15]; X, y, A, _ = load(); u, _e = users(A["rur"]); T, G = np.load(c.cache / "pred_tabular.npz"), np.load(c.cache / "pred_gnn.npz"); P = {k: T[k] for k in T.files} | {k: G[k] for k in G.files}; dr, ds, db = (np.diff(A[r].indptr) for r in ("rur", "rsr", "rtr")); rows, strat, cur, bt, ov = [], [], [], [], []
    for mode in ("用户隔离", "严格", "随机"):
        for seed in cfg["split_seeds"]:
            te = np.flatnonzero(split(y, cfg["ratio"], seed, None if mode == "随机" else u) == 2); yt = y[te]; names = [k.split("|")[2] for k in P if k.startswith(f"{mode}|{seed}|")]; pb = P[f"{mode}|{seed}|{BASE}"][te]
            for nm in names:
                p = P[f"{mode}|{seed}|{nm}"][te]
                for r in KR: k = int(len(te) * r + 1e-9); a, b = top(p, k), top(pb, k); rows.append({"设定": mode, "种子": seed, "模型": nm, "预算": r, "K": k, "命中": int(yt[a].sum()), "基线命中": int(yt[b].sum()), "净增加": int(yt[a].sum() - yt[b].sum()), "独有命中": int((a & ~b & (yt == 1)).sum()), "丢失命中": int((b & ~a & (yt == 1)).sum()), "新误伤": int((a & ~b & (yt == 0)).sum()), "每千条送审误报": 1000 * (1 - yt[a].mean())})
            if mode == "用户隔离":
                pq = P[f"{mode}|{seed}|{BEST}"][te]
                for lab, m in (("同用户边：孤立(只有这一条)", dr[te] == 0), ("同用户边：1-2条", (dr[te] > 0) & (dr[te] <= 2)), ("同用户边：3条以上", dr[te] > 2), ("同商家同月：低度(≤P25)", db[te] <= np.quantile(db, .25)), ("同商家同月：高度(≥P75)", db[te] >= np.quantile(db, .75))):
                    k = int(len(te) * .05); a, b = top(pq, k), top(pb, k); strat.append({"种子": seed, "分层": lab, "条数": int(m.sum()), "正例率": yt[m].mean(), "基线命中@5%": int((b & m & (yt == 1)).sum()), "关系模型命中@5%": int((a & m & (yt == 1)).sum()), "基线误伤@5%": int((b & m & (yt == 0)).sum()), "关系模型误伤@5%": int((a & m & (yt == 0)).sum()), "层内AP_基线": full(yt[m], pb[m], [.01])["AP"], "层内AP_关系模型": full(yt[m], pq[m], [.01])["AP"]})
            if mode == "用户隔离" and seed == 0:
                for nm in (BASE, "LGB +度数", BEST, "MLP(无图)", "SAGE 三种关系"):
                    o = np.cumsum(yt[order(P[f"{mode}|0|{nm}"][te])]); cur += [{"模型": nm, "送审比例": k / len(te), "命中": int(o[k - 1]), "召回": o[k - 1] / yt.sum(), "精确率": o[k - 1] / k} for k in np.unique((np.linspace(.002, .2, 60) * len(te)).astype(int))]
                gid = np.unique(u[te], return_inverse=True)[1]; idx = [np.flatnonzero(gid == i) for i in range(gid.max() + 1)]; rg = np.random.default_rng(0)
                for nm in (BEST, "LGB +度数", "SAGE 三种关系", "MLP(无图)"):
                    p = P[f"{mode}|0|{nm}"][te]; D = {r: [] for r in KR}
                    for _ in range(cfg["bootstrap"]):
                        j = np.concatenate([idx[i] for i in rg.integers(0, len(idx), len(idx))])
                        for r in KR: k = int(len(j) * r); D[r].append(yt[j][order(p[j], j)[:k]].sum() - yt[j][order(pb[j], j)[:k]].sum())
                    for r in KR: k = int(len(te) * r); bt.append({"模型": nm, "对照": BASE, "预算": r, "净增加": int(yt[top(p, k)].sum() - yt[top(pb, k)].sum()), "95%下": np.quantile(D[r], .025), "95%上": np.quantile(D[r], .975)})
    R = c.csv("04_budget_all.csv", rows); S = R.groupby(["设定", "模型", "预算"], sort=False)[["命中", "净增加", "独有命中", "丢失命中", "新误伤", "每千条送审误报"]].agg(["mean", "std"]).round(2); S.columns = ["_".join(x) for x in S.columns]; S["净增加为正的切分数"] = R.assign(q=R.净增加 > 0).groupby(["设定", "模型", "预算"], sort=False).q.sum(); S["切分数"] = R.groupby(["设定", "模型", "预算"], sort=False).size(); c.csv("04_budget_summary.csv", S.reset_index()); print(S[["命中_mean", "净增加_mean", "净增加_std", "净增加为正的切分数", "切分数"]].to_string())
    q = pd.DataFrame(strat); c.csv("04_strata.csv", q.groupby("分层", sort=False).mean(numeric_only=True).drop(columns="种子").reset_index()); print(pd.read_csv(c.res / "04_strata.csv").round(3).to_string()); c.csv("04_curve.csv", cur); print(c.csv("04_bootstrap.csv", bt).to_string())
    # 脱敏审核队列示例与局部图（种子 0，用户隔离）
    te = np.flatnonzero(split(y, cfg["ratio"], 0, u) == 2); s = P[f"用户隔离|0|{BEST}"]; b0 = P[f"用户隔离|0|{BASE}"]; o = te[order(s[te], te)]; rk0 = {n: i + 1 for i, n in enumerate(te[order(b0[te], te)])}; M, _d = nbr_mean(A["rur"], s[:, None]); Q = []
    for i, n in enumerate(o[:60]):
        why = [f"同用户还有 {dr[n]} 条评论，这些评论的平均模型分 {M[n,0]:.2f}" if dr[n] else "该用户只有这一条评论，没有同用户证据", f"同商家同星级 {ds[n]} 条、同商家同月 {db[n]} 条"]; why.append(f"只看单条特征时排第 {rk0[n]}") ; Q.append({"队列名次": i + 1, "匿名评论": f"R{i+1:03d}", "风险分": round(float(s[n]), 4), "分层": "孤立" if dr[n] == 0 else ("低度" if dr[n] <= 2 else "高度"), "进入原因(相关性，不是定罪)": "；".join(why), "误伤风险": "高：没有同用户证据，只凭单条特征" if dr[n] == 0 else "中：同一用户的正常评论可能被连带", "事后标签": "被平台过滤" if y[n] else "被推荐(误报)"})
    c.csv("04_queue_example.csv", Q[:20] + [x for x in Q[20:] if "误报" in x["事后标签"]][:5])
    cand = [n for n in o if 2 <= dr[n] <= 8 and y[n]]; n = cand[0]; nb = {r: A[r].indices[A[r].indptr[n]:A[r].indptr[n + 1]] for r in A}; pick = [n] + list(nb["rur"]) + list(np.random.default_rng(1).choice(nb["rsr"], min(8, len(nb["rsr"])), replace=False)) + list(np.random.default_rng(2).choice(nb["rtr"], min(6, len(nb["rtr"])), replace=False)); pick = list(dict.fromkeys(pick)); E = [(i, j, r) for r in A for i in range(len(pick)) for j in range(i) if A[r][pick[i], pick[j]]]; c.save("04_local_graph.json", {"节点": [{"id": i, "分": float(s[v]), "标签": int(y[v])} for i, v in enumerate(pick)], "边": E}); c.time("c04 对照", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
