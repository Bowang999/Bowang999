# -*- coding: utf-8 -*-
"""第二轮分流与误伤重算：只读 t10 存下的分数，不训练。规则见 第二轮分流重算_规则.md"""
from ct_lib import *
from t04_triage import outcome, pick


def logit(p): p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def main():
    c = Ctx("configs/content_review/text2.json"); te = old_data()["test"]; n = len(te); y = te.label.to_numpy().astype(int); g = np.load(c.cache.parent / c.cfg["base_run"] / "clusters.npy")[-n:]; w = 1e4 / n; R, F, D = [], [], {}
    raw = pd.read_csv(ROOT / "data/COLD/COLDataset/test.csv"); fine = next(k for k in raw.columns if "fine" in k); assert len(raw) == n and (raw["label"].to_numpy() == y).all(); te[fine] = raw[fine].to_numpy(); K = {"最高风险优先": ("最高风险优先", 0), "边界优先": ("边界不确定优先", 0), "边界优先(logit)": ("边界不确定优先", 1), "只看放行侧边界": ("边界(放行侧)", 0)}
    for sd in c.cfg["seeds"]:
        z = np.load(c.cache / f"RoBERTa_aug_{sd}.npz"); p = z["test"].astype(float); t = f1_threshold(z["valid_y"], z["valid"]); m, f = outcome(y, p, t, np.zeros(n, bool)); R.append({"种子": sd, "阈值": t, "策略": "不送审", "人审比例": 0., "漏放每万条": m * w, "误伤每万条": f * w})
        for v, q in te.groupby(fine).groups.items(): i = te.index.get_indexer(q); F.append({"种子": sd, "细分类": v, "条数": len(i), "判为冒犯": int((p[i] >= t).sum()), "比例": float((p[i] >= t).mean()), "判为冒犯的中位分": float(np.median(p[i][p[i] >= t])), "其中进入边界优先10%": float(pick("边界不确定优先", p, t, int(n * .1))[i][p[i] >= t].mean())})
        for r in (.05, .10, .20):
            k = int(np.floor(n * r)); o = [outcome(y, p, t, pick("随机", p, t, k, s)) for s in range(200)]; R.append({"种子": sd, "阈值": t, "策略": "随机", "人审比例": r, "漏放每万条": np.mean([a for a, _ in o]) * w, "误伤每万条": np.mean([b for _, b in o]) * w})
            for nm, (kind, lg) in K.items():
                rv = pick(kind, logit(p) if lg else p, logit(t) if lg else t, k); m, f = outcome(y, p, t, rv); R.append({"种子": sd, "阈值": t, "策略": nm, "人审比例": r, "送审命中率": y[rv].mean(), "送审里判对的比例": float(((p[rv] >= t) == (y[rv] == 1)).mean()), "漏放每万条": m * w, "误伤每万条": f * w}); D[nm, r, sd] = (((y == 1) & (p < t) & ~rv).astype(float), ((y == 0) & (p >= t) & ~rv).astype(float))
    adv = pd.read_csv(ROOT / "data/adv_test.csv").fillna(""); N = (adv.label == 0).to_numpy(); V = []
    for k, cn in (("raw", "原始"), ("aug", "仅增强")):
        for sd in c.cfg["seeds"]:
            z = np.load(c.cache / f"RoBERTa_{k}_{sd}.npz"); t = f1_threshold(z["valid_y"], z["valid"]); V.append({"方案": cn, "种子": sd, "改写": "没有改写", "正常评论误伤": float((z["test"][y == 0] >= t).mean())}); V += [{"方案": cn, "种子": sd, "改写": m, "正常评论误伤": float((z["adv_adv"][N & (adv.method == m).to_numpy()] >= t).mean())} for m in sorted(adv.method.unique())]
    V = c.csv("11_false_by_method.csv", V); print(V.pivot_table(index="改写", columns="方案", values="正常评论误伤").round(4).to_string()); B = []
    for r in (.05, .10, .20):
        for a in ("边界优先", "边界优先(logit)"):
            for j, nm in enumerate(("漏放", "误伤")):
                d = [D[a, r, s][j] - D["最高风险优先", r, s][j] for s in c.cfg["seeds"]]; e, lo, hi = boot_ratio(np.mean(d, 0), np.ones(n), g, 1000); s_ = [x.mean() * 1e4 for x in d]; B.append({"人审比例": r, "方案": a, "对照": "最高风险优先", "指标": nm + "每万条", "差": e * 1e4, "95%下": lo * 1e4, "95%上": hi * 1e4, "各种子差": " / ".join(f"{x:+.0f}" for x in s_), "结论": "可靠更低" if hi < 0 and max(s_) < 0 else "可靠更高" if lo > 0 and min(s_) > 0 else "分不出"})
    R = c.csv("11_triage.csv", R); F = c.csv("11_finegrained.csv", F); B = c.csv("11_triage_compare.csv", B)
    print(R.groupby(["人审比例", "策略"], sort=False)[["漏放每万条", "误伤每万条", "送审命中率", "送审里判对的比例"]].mean().round(3).to_string()); print(R[R.人审比例.isin([0, .1])].round(2).to_string()); print(F.pivot_table(index="细分类", columns="种子", values="比例").assign(均值=lambda d: d.mean(axis=1)).round(4).to_string()); print(B.round(1).to_string())


if __name__ == "__main__": main()
