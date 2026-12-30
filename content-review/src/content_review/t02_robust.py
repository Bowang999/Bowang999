# -*- coding: utf-8 -*-
"""鲁棒性 2×2：归一化、数据增强各自和一起的作用（TF-IDF+逻辑回归，固定训练流程）。
训练集先按近重复簇切成 拟合/验证/校准 三份，再只对拟合部分做增强，衍生样本不会跨集。"""
import random, time
from ct_lib import *
from perturb import METHODS, build_homophone_table, normalize, perturb
from s01_text_baseline import fit_tfidf_lr, score


def group_split(D, g_all, cfg):
    tr = D["train"].copy(); tr["g"] = g_all[:len(tr)]; r = np.random.default_rng(cfg["seed"]); u = r.permutation(tr.g.unique()); a, b = int(len(u) * cfg["split"]["fit"]), int(len(u) * (cfg["split"]["fit"] + cfg["split"]["valid"])); part = {**dict.fromkeys(u[:a], "fit"), **dict.fromkeys(u[a:b], "valid"), **dict.fromkeys(u[b:], "calib")}; tr["part"] = tr.g.map(part)
    ev = set(g_all[len(tr):]); tr["overlap_eval"] = tr.g.isin(ev); return tr


def augment(d, cw, homo, seed, methods):
    """抽 50% 冒犯样本 + 等量正常样本各改写一次。正常样本也改写，避免“有怪字=违规”。"""
    r = random.Random(seed); pos = d[d.label == 1].sample(frac=.5, random_state=seed); neg = d[d.label == 0].sample(n=min(len(pos), int((d.label == 0).sum())), random_state=seed); e = []
    for t, y in pd.concat([pos, neg])[["text", "label"]].itertuples(index=False):
        a = perturb(t, r.choice(methods), cw, homo, .2, r)
        if a != t: e.append((a, y))
    return pd.concat([d[["text", "label"]], pd.DataFrame(e, columns=["text", "label"])], ignore_index=True)


def main():
    t0 = time.time(); c = Ctx(); cfg = c.cfg; D = old_data(); g = np.load(c.cache / "clusters.npy"); tr = group_split(D, g, cfg); te = D["test"]; gt = g[-len(te):]; tr[["part", "g", "overlap_eval"]].reset_index(names="行号").to_csv(c.cache / "train_split.csv", index=False); fit, va, ca = (tr[tr.part == p] for p in ("fit", "valid", "calib"))
    c.csv("02_split.csv", [{"部分": p, "条数": int((tr.part == p).sum()), "簇数": tr.g[tr.part == p].nunique(), "冒犯率": tr.label[tr.part == p].mean()} for p in ("fit", "valid", "calib")])
    vec, clf = fit_tfidf_lr(fit.text, fit.label); cw = {t: float(clf.coef_[0][j]) for t, j in vec.vocabulary_.items() if len(t) == 1 and "一" <= t <= "鿿"}; homo = build_homophone_table(fit.text.tolist())
    adv = pd.read_csv(ROOT / "data/adv_test.csv", dtype={"text_orig": str, "text_adv": str}).fillna(""); idt = lambda s: s; keep = {}
    V = [("原始", 0, 0, None)] + [("仅归一化", 1, 0, None)] + [("仅增强", 0, 1, None), ("归一化+增强", 1, 1, None)] + [(f"归一化+增强(训练时没见过{m})", 1, 1, m) for m in ("homophone", "pinyin")]; R1, R2 = [], []
    for nm, nz, ag, hold in V:
        f = normalize if nz else idt
        for sd in (cfg["aug_seeds"] if ag else [0]):
            T = augment(fit, cw, homo, sd, [m for m in METHODS if m != hold]) if ag else fit; vv, cc = fit_tfidf_lr(T.text.map(f), T.label); s = lambda x: score(vv, cc, [f(t) for t in x]); th = f1_threshold(va.label, s(va.text)); pt = s(te.text); R1.append({"方案": nm, "增强种子": sd, "训练条数": len(T), **report(te.label, pt, th)})
            po, pa = s(adv.text_orig), s(adv.text_adv); keep[nm, sd] = (po >= th, pa >= th)
            if hold is None and sd in (0, cfg["aug_seeds"][0]): np.savez(c.cache / f"tfidf_{nm}.npz", valid=s(va.text), valid_y=va.label, calib=s(ca.text), calib_y=ca.label, dev=s(D["dev"].text), dev_y=D["dev"].label, test=pt, test_y=te.label, threshold=th)
            for m in METHODS + ["ALL"]:
                k = np.ones(len(adv), bool) if m == "ALL" else (adv.method == m).to_numpy(); P, N = k & (adv.label == 1), k & (adv.label == 0); a, b = keep[nm, sd]
                R2.append({"方案": nm, "增强种子": sd, "改写": m, "冒犯改写条数": int(P.sum()), "干净召回": a[P].mean(), "改写召回": b[P].mean(), "原本抓到(分母)": int((a & P).sum()), "改写后漏判(分子)": int((a & ~b & P).sum()), "绕过率": (a & ~b & P).sum() / (a & P).sum(), "正常样本误伤_原文": a[N].mean(), "正常样本误伤_改写": b[N].mean()})
        print(nm, f"{time.time()-t0:.0f}s", flush=True)
    c.csv("02_clean.csv", R1); E = c.csv("02_evasion.csv", R2); q = E[E.改写 != ""].groupby(["方案", "改写"], sort=False)[["干净召回", "改写召回", "绕过率", "正常样本误伤_改写"]].mean(); c.csv("02_evasion_mean.csv", q.reset_index()); print(q.round(3).to_string())
    # 共同识别正确的样本上配对比较，按原句簇重采样
    grp = gt[adv.idx.to_numpy()]; P = (adv.label == 1).to_numpy(); s0 = cfg["aug_seeds"][0]; B = []
    for a, b in [("原始", "仅归一化"), ("原始", "仅增强"), ("仅增强", "归一化+增强"), ("仅归一化", "归一化+增强"), ("原始", "归一化+增强")]:
        A_, B_ = keep[a, 0 if a in ("原始", "仅归一化") else s0], keep[b, 0 if b in ("原始", "仅归一化") else s0]
        for m in METHODS + ["ALL"]:
            k = P & A_[0] & B_[0] & (True if m == "ALL" else (adv.method == m).to_numpy()); d, lo, hi = boot_ratio(((~B_[1]).astype(float) - (~A_[1]).astype(float)) * k, k.astype(float), grp, cfg["bootstrap"]); B.append({"对照": a, "方案": b, "改写": m, "共同正确样本": int(k.sum()), "对照漏判": int((k & ~A_[1]).sum()), "方案漏判": int((k & ~B_[1]).sum()), "绕过率差": d, "95%下": lo, "95%上": hi})
    c.csv("02_paired.csv", B); print(pd.DataFrame(B)[lambda x: x.改写 == "ALL"].round(4).to_string())
    # 改写改掉了多少：给人工核读用的抽样（分层固定种子）
    from perturb import CJK
    adv["改动汉字占比"] = [1 - sum(x in set(CJK.findall(b)) for x in CJK.findall(a)) / max(len(CJK.findall(a)), 1) for a, b in zip(adv.text_orig, adv.text_adv)]; c.csv("02_change_ratio.csv", adv.groupby("method").改动汉字占比.describe().reset_index()); adv.groupby(["method", "label"]).sample(5, random_state=1).to_csv(c.cache / "manual_check_sample.csv", index=False, encoding="utf-8-sig"); c.time("t02 鲁棒性", t0)


if __name__ == "__main__": main()
