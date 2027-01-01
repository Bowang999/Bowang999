# -*- coding: utf-8 -*-
"""第二轮：LightGBM、无图网络、图网络同等力度调参。每类 N 组随机超参数，只在切分 0 的开发集上选；
选定后在 5 个切分 × 3 个随机种子（共 15 次）上评估。每组结果随跑随存，可断点续跑。"""
import json, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from c07_nets import *


FAM = ("LGB单条", "LGB关系", "MLP单条", "MLP关系", "图网络(原始特征)", "图网络(同样特征)"); MAIN = "图网络(同样特征)"   # 主比较（看结果前定好）：MAIN 对 LGB关系，两者输入特征相同，图网络另外多看图结构


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def lgb_sample(r): return {"num_leaves": int(r.choice([31, 63, 127, 255])), "min_data_in_leaf": int(r.choice([5, 10, 20, 40, 80])), "learning_rate": float(r.choice([.02, .03, .05, .08])), "feature_fraction": float(r.uniform(.2, 1)), "bagging_fraction": float(r.uniform(.5, 1)), "bagging_freq": 1, "lambda_l2": float(10 ** r.uniform(-1, 1.5)), "max_bin": int(r.choice([255, 1023]))}


def fit_lgb(F_, y, p, hp, seed):
    b = {"objective": "binary", "metric": "average_precision", "verbose": -1, "num_threads": 0, "seed": seed, **hp}; q = {"max_bin": b.pop("max_bin")}; d = lgb.Dataset(F_[p == 0], y[p == 0], params=q); v = lgb.Dataset(F_[p == 1], y[p == 1], reference=d, params=q); m = lgb.train(b, d, 20000, [v], callbacks=[lgb.early_stopping(100, verbose=False)]); s = m.predict(F_); return float(AP(y[p == 1], s[p == 1])), s, m.best_iteration, int(m.current_iteration() >= 20000)


def main(cfgp):
    c = Ctx(cfgp); cfg = c.cfg; t0 = time.time(); X, y, A, _ = load(); u, _e = users(A["rur"]); al = ("rur", "rsr", "rtr"); nr = ("rsr", "rtr"); print("设备", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", flush=True); N, SD = cfg["trials"], cfg["init_seeds"]
    deg = lambda G, w: np.column_stack([np.log1p(np.asarray(G[r].sum(1)).ravel()) for r in w]).astype(np.float32)
    def data(fam, G, w): return {"LGB单条": lambda: X, "LGB关系": lambda: np.hstack([X, rel_features(X, G, which=w)[0]]), "MLP单条": lambda: X, "MLP关系": lambda: np.hstack([X, rel_features(X, G, which=w)[0]]), "图网络(原始特征)": lambda: np.hstack([X, deg(G, w)]), "图网络(同样特征)": lambda: np.hstack([X, rel_features(X, G, which=w)[0], deg(G, w)])}[fam]()
    lf = c.res / "08_trials.jsonl"; done = [json.loads(l) for l in lf.open(encoding="utf-8")] if lf.exists() else []; have = {(d["类"], d["组"]) for d in done}; p0 = split(y, cfg["ratio"], 0, u); P0 = {r: adj(A[r]) for r in al}
    for fam in FAM:
        F_ = data(fam, A, al)
        for i in range(N):
            if (fam, i) in have: continue
            r = np.random.default_rng([i, sum(map(ord, fam))]); t = time.time()
            try:
                if fam.startswith("LGB"): hp = lgb_sample(r); a, _s, it, cap = fit_lgb(F_, y, p0, hp, 0)
                else: hp = sample(r, al); a, _s, it, cap = train(F_, y, p0, P0, al if fam.startswith("图网络") else (), hp, 0, cfg["max_ep"])
                d = {"类": fam, "组": i, "开发AP": a, "轮数": it, "碰到轮数上限": cap, "秒": round(time.time() - t, 1), "超参数": hp}
            except RuntimeError as e:
                if "out of memory" not in str(e): raise
                torch.cuda.empty_cache(); d = {"类": fam, "组": i, "开发AP": -1, "轮数": 0, "秒": 0, "超参数": hp, "备注": "显存不足，跳过"}
            done.append(d)
            with lf.open("a", encoding="utf-8") as w: w.write(json.dumps(d, ensure_ascii=False) + "\n")
            print(fam, i, round(d["开发AP"], 4), it, d["秒"], "s", f"累计{time.time()-t0:.0f}s", flush=True)
    best = {f: max((d for d in done if d["类"] == f), key=lambda d: d["开发AP"]) for f in {d["类"] for d in done}}; c.save("08_chosen.json", best); c.csv("08_tuning_summary.csv", [{"类": f, "试验数": sum(d["类"] == f for d in done), "最好开发AP": b["开发AP"], "中位开发AP": float(np.median([d["开发AP"] for d in done if d["类"] == f])), "总耗时秒": sum(d["秒"] for d in done if d["类"] == f)} for f, b in best.items()])
    c.time("c08 调参", t0); t0 = time.time(); prod = connected_components(A["rsr"] + A["rtr"], directed=False)[1]
    pf = c.cache / "pred"; pf.mkdir(exist_ok=True); rows, S = [], {}
    for mode, w, seeds in (("用户隔离", al, cfg["split_seeds"]), ("严格(去掉同用户边)", nr, cfg["split_seeds"]), ("商家隔离", al, cfg["split_seeds"])):
        for sd in seeds:
            p = split(y, cfg["ratio"], sd, prod if mode == "商家隔离" else u); G = {k: restrict(A[k], p == 0) for k in al} if mode.startswith("严格") else A; Pg = None; dv, te = p == 1, p == 2
            for fam in FAM:
                ps = []
                for k in SD:
                    f = pf / f"{mode[:2]}_{sd}_{fam}_{k}.npy"
                    if f.exists(): s = np.load(f)
                    else:
                        F_ = data(fam, G, w); hp = best[fam]["超参数"]
                        if fam.startswith("LGB"): _a, s, it, _c = fit_lgb(F_, y, p, hp, k)
                        else:
                            if fam.startswith("图网络") and Pg is None: Pg = {r: adj(G[r]) for r in w}
                            _a, s, it, _c = train(F_, y, p, Pg, w if fam.startswith("图网络") else (), hp, k, cfg["max_ep"])
                        np.save(f, s.astype(np.float32))
                    ps.append(s); rows.append({"设定": mode, "切分": sd, "模型": fam, "种子": k, "开发AP": float(AP(y[dv], s[dv])), **full(y[te], s[te], cfg["k_rates"])})
                S[fam] = np.mean([logit(q) for q in ps], 0); rows.append({"设定": mode, "切分": sd, "模型": fam + "(种子平均)", "种子": -1, "开发AP": float(AP(y[dv], S[fam][dv])), **full(y[te], S[fam][te], cfg["k_rates"])})
            z = lambda v: (v - v[dv].mean()) / v[dv].std(); W = np.linspace(0, 1, 21); wa = W[int(np.argmax([AP(y[dv], ((1 - a) * z(S["LGB关系"]) + a * z(S[MAIN]))[dv]) for a in W]))]; e = (1 - wa) * z(S["LGB关系"]) + wa * z(S[MAIN]); rows.append({"设定": mode, "切分": sd, "模型": "LGB关系+图网络 融合", "种子": -1, "融合中图网络权重": wa, "开发AP": float(AP(y[dv], e[dv])), **full(y[te], e[te], cfg["k_rates"])}); np.savez(c.cache / f"ens_{mode[:2]}_{sd}.npz", te=np.flatnonzero(te), e=e[te], **{f"m{i}": S[f][te] for i, f in enumerate(FAM)}); c.csv("08_all.csv", rows); print(mode, sd, {r["模型"]: round(r["AP"], 4) for r in rows[-len(FAM) * (len(SD) + 1) - 1:] if r["种子"] == -1}, f"{time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); q = R[R.种子 == -1]; num = ["开发AP", "AP", "AUC"] + [f"{a}@{r:.0%}" for r in cfg["k_rates"] for a in ("命中", "精确率", "召回")]; T = q.groupby(["设定", "模型"], sort=False)[num].agg(["mean", "std"]); T.columns = [f"{a}_{'均值' if b == 'mean' else '标准差'}" for a, b in T.columns]; T["单种子AP均值"] = [R[(R.设定 == a) & (R.模型 == b.removesuffix("(种子平均)")) & (R.种子 >= 0)].AP.mean() for a, b in T.index]; c.csv("08_summary.csv", T.reset_index()); print(T[["AP_均值", "AP_标准差", "单种子AP均值", "命中@1%_均值", "命中@5%_均值", "命中@10%_均值"]].round(4).to_string())
    W = q.pivot_table(index=["设定", "切分"], columns="模型", values="AP"); D = []
    for m in ("用户隔离", "严格(去掉同用户边)", "商家隔离"):
        for a, b in ((MAIN + "(种子平均)", "LGB关系(种子平均)"), ("图网络(原始特征)(种子平均)", "LGB关系(种子平均)"), (MAIN + "(种子平均)", "MLP关系(种子平均)"), ("图网络(原始特征)(种子平均)", "MLP单条(种子平均)"), ("LGB关系+图网络 融合", "LGB关系(种子平均)"), ("LGB关系(种子平均)", "LGB单条(种子平均)")): d = (W.loc[m, a] - W.loc[m, b]).to_numpy(); D.append({"设定": m, "方案": a, "对照": b, "AP差均值": d.mean(), "最小": d.min(), "最大": d.max(), "方案更好的切分数": int((d > 0).sum()), "切分数": len(d), "结论": "可靠更好" if d.min() > 0 else "可靠更差" if d.max() < 0 else "分不出"})
    print(c.csv("08_compare.csv", D).round(4).to_string())
    # 切分 0 按用户重采样
    z = np.load(c.cache / "ens_用户_0.npz"); te, yt = z["te"], y[z["te"]]; g = np.unique(u[te], return_inverse=True)[1]; ix = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1]); r = np.random.default_rng(0); J = [np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]) for _ in range(cfg["bootstrap"])]; B = []
    for a, b, n in ((f"m{FAM.index(MAIN)}", "m1", "图网络(同样特征) 对 LGB关系"), ("e", "m1", "融合 对 LGB关系")): v = [AP(yt[j], z[a][j]) - AP(yt[j], z[b][j]) for j in J]; B.append({"比较": n, "AP差": AP(yt, z[a]) - AP(yt, z[b]), "95%下": np.quantile(v, .025), "95%上": np.quantile(v, .975)})
    print(c.csv("08_bootstrap.csv", B).round(4).to_string()); c.time("c08 最终评估", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/round2.json")
