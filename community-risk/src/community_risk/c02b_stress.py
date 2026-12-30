# -*- coding: utf-8 -*-
"""补充压力测试（看过 c02 结果后追加）：
A 严格设定去掉同用户边：新用户在训练图里没有同用户邻居，保留这类边会让训练/测试特征分布不一致。
B 商家隔离：同商家评论不跨集。商家 = 同商家同星级 ∪ 同商家同月 的连通分量；同一用户可能跨集（与用户隔离互补）。"""
import sys, time
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from cm_lib import *
from c02_tabular import fit


def main(cfgp):
    t0 = time.time(); c = Ctx(cfgp); cfg = c.cfg; X, y, A, _ = load(); u, _e = users(A["rur"]); hp = {"num_leaves": 63, "min_data_in_leaf": 20}; rows = []; n, prod = connected_components(A["rsr"] + A["rtr"], directed=False); sz = np.bincount(prod); print("商家分量", n, "最大", sz.max(), flush=True); P = {}
    c.save("02b_product.json", {"商家分量数": int(n), "最大分量评论数": int(sz.max()), "中位": float(np.median(sz)), "说明": "由关系边推断的商家分组，数据没有直接给商家 ID"})
    for seed in cfg["split_seeds"][:3]:
        p = split(y, cfg["ratio"], seed, u); G = {k: restrict(M, p == 0) for k, M in A.items()}; te = p == 2
        for nm, kw in (("+度数+邻域属性(去掉同用户边)", dict(which=("rsr", "rtr"))), ("+度数(去掉同用户边)", dict(which=("rsr", "rtr"), attr=False)), ("+邻域属性(去掉同用户边与度数)", dict(which=("rsr", "rtr"), degree=False))):
            F = np.hstack([X, rel_features(X, G, **kw)[0]]); m = fit(cfg, hp, F, y, p); s = m.predict(F); rows.append({"设定": "严格", "种子": seed, "模型": "LGB " + nm, **full(y[te], s[te], cfg["k_rates"])}); print(rows[-1]["模型"], seed, round(rows[-1]["AP"], 4), f"{time.time()-t0:.0f}s", flush=True)
        p = split(y, cfg["ratio"], seed, prod); te = p == 2; tr = set(u[p == 0])
        for nm, kw in (("原始32维", None), ("+度数", dict(attr=False)), ("+度数+邻域属性", {})):
            F = X if kw is None else np.hstack([X, rel_features(X, A, **kw)[0]]); m = fit(cfg, hp, F, y, p); s = m.predict(F); rows.append({"设定": "商家隔离", "种子": seed, "模型": "LGB " + nm, **full(y[te], s[te], cfg["k_rates"]), "测试用户也在训练集比例": float(np.mean([a in tr for a in u[te]]))}); print("商家隔离", nm, seed, round(rows[-1]["AP"], 4), f"{time.time()-t0:.0f}s", flush=True)
    R = c.csv("02b_stress_all.csv", rows); S = R.groupby(["设定", "模型"], sort=False)[["n", "正例", "AP", "AUC", "命中@1%", "K@1%", "召回@5%", "精确率@5%"]].mean(); S["AP_标准差"] = R.groupby(["设定", "模型"], sort=False).AP.std(); print(c.csv("02b_stress_summary.csv", S.reset_index()).round(4).to_string()); c.time("c02b 压力测试", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
