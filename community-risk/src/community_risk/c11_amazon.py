# -*- coding: utf-8 -*-
"""Amazon 验证：第二轮的做法原样搬到一份没用过的数据上。规则见 第三轮_Amazon验证_规则.md。可断点续跑。"""
import json, os, sys, time, urllib.request, zipfile
import numpy as np, pandas as pd
from c07_nets import *
from c08_tune import lgb_sample, fit_lgb, logit

SMOKE = "--smoke" in sys.argv; N, SPL, SEEDS, EP, NB = (2, [0, 1], [1, 2], 30, 50) if SMOKE else (40, [0, 1, 2, 3, 4], [1, 2, 3], 20000, 1000)
RUN = "c3_amazon_smoke" if SMOKE else "c3_amazon"; RES, CACHE = ROOT / "results/community_risk" / RUN, ROOT / "cache/community_risk" / RUN; (CACHE / "pred").mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
L, G, M, S1 = "LGB关系", "图网络(原始特征)", "MLP单条", "LGB单条"; FAM = (S1, L, M, G); al = ("rur", "rsr", "rtr"); NET = {"rur": "net_upu", "rsr": "net_usu", "rtr": "net_uvu"}   # 沿用第二轮的三个代号，含义见规则


def load_amazon():
    from scipy.io import loadmat
    f = ROOT / "data/Amazon/Amazon.mat"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); z = f.parent / "Amazon.zip"; urllib.request.urlretrieve("https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip", z); zipfile.ZipFile(z).extract("Amazon.mat", f.parent)
    m = loadmat(f); X = m["features"]; X = np.asarray(X.todense() if hasattr(X, "todense") else X, np.float32); y = m["label"].ravel().astype(int); return X, y, {k: sp.csr_matrix(m[v], dtype=np.float32) for k, v in NET.items()}


def main():
    t0 = time.time(); print("设备", DEV, flush=True); X, y, A = load_amazon(); lab = np.arange(len(y)) >= 3305; grp = np.unique(X[lab], axis=0, return_inverse=True)[1].ravel()
    def part(sd): p = np.full(len(y), 3); p[lab] = split(y[lab], [.6, .2, .2], sd, grp); return p
    deg = lambda g: np.column_stack([np.log1p(np.asarray(g[r].sum(1)).ravel()) for r in al]).astype(np.float32)
    data = lambda f, g: np.hstack([X, rel_features(X, g)[0]]) if f == L else np.hstack([X, deg(g)]) if f == G else X
    lf = RES / "11_trials.jsonl"; done = [json.loads(l) for l in lf.open(encoding="utf-8")] if lf.exists() else []; have = {(d["类"], d["组"]) for d in done}; p0 = part(0); P0 = {r: adj(A[r]) for r in al}
    for fam in FAM:
        F_ = data(fam, A)
        for i in range(N):
            if (fam, i) in have: continue
            r = np.random.default_rng([i, sum(map(ord, fam))]); t = time.time()
            try:
                if fam.startswith("LGB"): hp = lgb_sample(r); a, _s, it, cap = fit_lgb(F_, y, p0, hp, 0)
                else: hp = sample(r, al); a, _s, it, cap = train(F_, y, p0, P0, al if fam == G else (), hp, 0, EP)
            except RuntimeError as e:
                if "out of memory" not in str(e): raise
                torch.cuda.empty_cache(); a, it, cap = -1., 0, 0
            d = {"类": fam, "组": i, "开发AP": float(a), "轮数": int(it), "碰到轮数上限": int(cap), "秒": round(time.time() - t, 1), "超参数": hp}; done.append(d)
            with lf.open("a", encoding="utf-8") as w: w.write(json.dumps(d, ensure_ascii=False) + "\n")
            print(fam, i, round(d["开发AP"], 4), it, d["秒"], "s", f"累计{time.time()-t0:.0f}s", flush=True)
    best = {f: max((d for d in done if d["类"] == f), key=lambda d: d["开发AP"]) for f in FAM}; (RES / "11_chosen.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    del P0; rows, comp = [], []; W = np.linspace(0, 1, 21)
    def fuse(a, b, dv):
        z = lambda v: (v - v[dv].mean()) / v[dv].std(); a, b = z(a), z(b); w = W[int(np.argmax([AP(y[dv], ((1 - t) * a + t * b)[dv]) for t in W]))]; return (1 - w) * a + w * b, float(w)
    # 先把所有模型训练完，再统一看测试集
    for mode in ("普通", "严格"):
        for sd in SPL:
            p = part(sd); g = {k: restrict(A[k], p == 0) for k in al} if mode == "严格" else A; Pg = None
            for fam in FAM:
                for k in SEEDS:
                    f = CACHE / "pred" / f"{mode}_{sd}_{fam}_{k}.npy"
                    if f.exists(): continue
                    F_ = data(fam, g); hp = best[fam]["超参数"]
                    if fam.startswith("LGB"): a, s, _i, _c = fit_lgb(F_, y, p, hp, k)
                    else:
                        if fam == G and Pg is None: Pg = {r: adj(g[r]) for r in al}
                        a, s, _i, _c = train(F_, y, p, Pg, al if fam == G else (), hp, k, EP)
                    np.save(f, np.asarray(s, np.float32)); print("最终", mode, sd, fam, k, "开发AP", round(float(a), 4), f"{time.time()-t0:.0f}s", flush=True)
    names = [S1, L, M, G, "融合 LGB+图网络", "融合 LGB+MLP单条"]; one_rows = []
    for mode in ("普通", "严格"):
        D, BS, one = [], [], {k: [] for k in SEEDS}
        for sd in SPL:
            p = part(sd); dv, te = p == 1, p == 2; yt = y[te]; S = {f: [logit(np.load(CACHE / "pred" / f"{mode}_{sd}_{f}_{k}.npy").astype(float)) for k in SEEDS] for f in FAM}; E = {f: np.mean(v, 0) for f, v in S.items()}; E[names[4]], w1 = fuse(E[L], E[G], dv); E[names[5]], w2 = fuse(E[L], E[M], dv)
            for f in names: rows.append({"设定": mode, "切分": sd, "模型": f, "第二个模型权重": {names[4]: w1, names[5]: w2}.get(f), **full(yt, E[f][te], [.01, .05, .1])})
            for j, k in enumerate(SEEDS):
                f1, _w = fuse(S[L][j], S[G][j], dv); q = [AP(yt, S[f][j][te]) for f in FAM] + [AP(yt, f1[te])]; one[k].append(q[4] - q[1]); one_rows.append({"设定": mode, "切分": sd, "种子": k, **dict(zip([*FAM, names[4]], q))})
            g = np.unique(grp[te[lab]], return_inverse=True)[1]; ix = np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g))[:-1]); r = np.random.default_rng(sd); T = [E[f][te] for f in names]; B = []
            for _b in range(NB): j = np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]); B.append([AP(yt[j], t[j]) for t in T])
            BS.append(B); D.append([AP(yt, t) for t in T])
        D, B = np.array(D), np.mean(BS, 0)
        for a, b in ((4, 1), (4, 3), (4, 5), (1, 0), (3, 1)):
            d = D[:, a] - D[:, b]; lo, hi = np.quantile(B[:, a] - B[:, b], [.025, .975]); sg = [float(np.mean(one[k])) for k in SEEDS] if (a, b) == (4, 1) else None
            comp.append({"设定": mode, "方案": names[a], "对照": names[b], "AP差均值": d.mean(), "95%下": lo, "95%上": hi, "最小": d.min(), "最大": d.max(), "更好的切分数": int((d > 0).sum()), "单种子差": "" if sg is None else " / ".join(f"{v:+.4f}" for v in sg), "单种子更高次数": "" if sg is None else f"{sum(v > 0 for k in one for v in one[k])}/{len(SPL)*len(SEEDS)}", "结论": "可靠更好" if d.min() > 0 and lo > 0 and (sg is None or min(sg) > 0) else "可靠更差" if d.max() < 0 and hi < 0 and (sg is None or max(sg) < 0) else "分不出"})
    R = pd.DataFrame(rows); R.to_csv(RES / "11_amazon.csv", index=False, encoding="utf-8-sig"); C = pd.DataFrame(comp); C.to_csv(RES / "11_amazon_compare.csv", index=False, encoding="utf-8-sig"); pd.DataFrame(one_rows).to_csv(RES / "11_amazon_single.csv", index=False, encoding="utf-8-sig")
    print(R.groupby(["设定", "模型"], sort=False)[["AP", "AUC", "命中@10%", "每千条误报@10%"]].mean().round(4).to_string()); print(C.round(4).to_string()); print(f"完成，{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__": main()
