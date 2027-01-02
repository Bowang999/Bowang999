# -*- coding: utf-8 -*-
"""第二轮文字审核：TF-IDF+逻辑回归 与 RoBERTa 同样多组随机搜索（训练集内部的验证部分选），
选定后 原始/仅归一化/仅增强/两者都用 四种方案各训练 3 个种子（增强样本也随种子变），全部训练完再统一评测试集。"""
import argparse, gc
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
from r2_lib import *
from perturb import METHODS, build_homophone_table, normalize
from t02_robust import augment, group_split
from s01_text_baseline import fit_tfidf_lr

VAR = {"raw": (0, 0), "norm": (1, 0), "aug": (0, 1), "both": (1, 1)}; CN = {"raw": "原始", "norm": "仅归一化", "aug": "仅增强", "both": "归一化+增强"}


def main(cfgp):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t0 = time.time(); c = Ctx(cfgp); cfg = c.cfg; D = old_data(); g = np.load(c.cache.parent / cfg["base_run"] / "clusters.npy"); tr = group_split(D, g, cfg); fit, va, ca = (tr[tr.part == p] for p in ("fit", "valid", "calib")); te = D["test"]; adv = pd.read_csv(ROOT / "data/adv_test.csv", dtype={"text_orig": str, "text_adv": str}).fillna(""); q = cfg["limit"]; gt = g[-len(te):]
    v, m = fit_tfidf_lr(fit.text, fit.label); cw = {t: float(m.coef_[0][j]) for t, j in v.vocabulary_.items() if len(t) == 1 and "一" <= t <= "鿿"}; homo = build_homophone_table(fit.text.tolist()); idt = lambda s: s
    if q: fit, va, ca, te, gt, adv = fit[:q], va[:200], ca[:200], te[:300], gt[:300], adv[adv.idx < 300]
    def traindata(k, sd): T = augment(fit, cw, homo, cfg["aug_seeds"][sd], METHODS) if VAR[k][1] else fit[["text", "label"]]; return T.reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(cfg["bert"]); enc = lambda x: tok(list(x), truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEV)
    @torch.no_grad()
    def pred(net, x):
        o = np.zeros(len(x)); ix = np.argsort([len(t) for t in x]); x = np.asarray(x, object)
        for s in range(0, len(x), 256):
            with torch.autocast(DEV, enabled=DEV == "cuda"): z = net(**enc(x[ix[s:s + 256]])).logits
            o[ix[s:s + 256]] = torch.softmax(z.float(), -1)[:, 1].cpu().numpy()
        return o
    def bert(hp, k, T, seed):
        torch.manual_seed(seed); f = normalize if VAR[k][0] else idt; X = np.array([f(t) for t in T.text], object); Y = torch.from_numpy(T.label.to_numpy().astype(np.int64)).to(DEV); xv = [f(t) for t in va.text]; net = AutoModelForSequenceClassification.from_pretrained(cfg["bert"], num_labels=2, classifier_dropout=hp["drop"]).to(DEV); hd = [p for n, p in net.named_parameters() if n.startswith("classifier")]; ids = {id(p) for p in hd}
        r = loop(net, [{"params": [p for p in net.parameters() if id(p) not in ids], "lr": hp["lr"], "weight_decay": hp["wd"]}, {"params": hd, "lr": hp["lr"] * hp["head"], "weight_decay": hp["wd"]}], lambda j: torch.nn.functional.cross_entropy(net(**enc(X[j])).logits.float(), Y[torch.from_numpy(j).to(DEV)], label_smoothing=hp["ls"]), lambda: AP(va.label, pred(net, xv)), len(X), hp["bs"], seed, cfg["max_epochs"]); return net, f, r
    def tfidf(hp, k, T, seed): f = normalize if VAR[k][0] else idt; v = TfidfVectorizer(analyzer="char", ngram_range=(1, hp["n"]), min_df=hp["min_df"], sublinear_tf=hp["sub"], max_features=300000); m = LogisticRegression(C=hp["C"], max_iter=3000, class_weight=hp["cw"], random_state=seed).fit(v.fit_transform([f(t) for t in T.text]), T.label); return lambda x: m.predict_proba(v.transform([f(t) for t in x]))[:, 1]
    sb = lambda r: {"lr": float(10 ** r.uniform(-5.1, -4.2)), "wd": float(r.choice([0., .01, .05])), "drop": float(r.choice([.1, .2, .3])), "bs": int(r.choice([16, 32, 64])), "head": float(r.choice([1., 5., 20.])), "ls": float(r.choice([0., .05, .1]))}
    st = lambda r: {"n": int(r.choice([2, 3, 4, 5])), "min_df": int(r.choice([1, 2, 5])), "sub": bool(r.integers(0, 2)), "C": float(10 ** r.uniform(-1, 1.5)), "cw": [None, "balanced"][int(r.integers(0, 2))]}
    T = Trials(c, "10_trials"); R0 = traindata("raw", 0)
    def fb(hp): net, f, r = bert(hp, "raw", R0, 0); del net; gc.collect(); return dict(zip(("验证AP", "轮", "碰到轮数上限"), r))
    H = {"TF-IDF": T.run("TF-IDF", cfg["trials"], st, lambda hp: {"验证AP": AP(va.label, tfidf(hp, "raw", R0, 0)(va.text))}), "RoBERTa": T.run("RoBERTa", cfg["trials"], sb, fb)}; c.csv("10_tuning.csv", T.summary()); c.save("10_chosen.json", H); print("选定", H, flush=True)
    for fam in H:
        for k in VAR:
            for i, sd in enumerate(cfg["seeds"]):
                o = c.cache / f"{fam}_{k}_{sd}.npz"
                if o.exists(): continue
                X = traindata(k, i)
                if fam == "TF-IDF": s = tfidf(H[fam], k, X, sd); info = (0, 0, 0)
                else: net, f, info = bert(H[fam], k, X, sd); s = lambda x: pred(net, [f(t) for t in x])
                np.savez(o, valid=s(va.text), valid_y=va.label, calib=s(ca.text), calib_y=ca.label, test=s(te.text), adv_orig=s(adv.text_orig), adv_adv=s(adv.text_adv), info=info)
                if fam != "TF-IDF": del net; gc.collect()
                print("  最终", fam, k, sd, "验证AP", round(AP(va.label, np.load(o)["valid"]), 4), f"{time.time()-t0:.0f}s", flush=True)
    # ---- 统一评测试集 ----
    y = te.label.to_numpy(); P, N = (adv.label == 1).to_numpy(), (adv.label == 0).to_numpy(); R, E, Q = [], [], {}
    for fam in H:
        for k in VAR:
            for sd in cfg["seeds"]:
                z = np.load(c.cache / f"{fam}_{k}_{sd}.npz"); t = f1_threshold(z["valid_y"], z["valid"]); a, b = z["adv_orig"] >= t, z["adv_adv"] >= t; Q[fam, k, sd] = (z["test"], t, a, b); R.append({"模型": fam, "方案": CN[k], "种子": sd, "最佳轮": z["info"][1], "碰到轮数上限": z["info"][2], **report(y, z["test"], t), "绕过率": (a & ~b & P).sum() / max((a & P).sum(), 1), "改写召回": b[P].mean(), "正常误伤_改写": b[N].mean()})
                for me in METHODS: q_ = (adv.method == me).to_numpy() & P; E.append({"模型": fam, "方案": CN[k], "种子": sd, "改写": me, "绕过率": (a & ~b & q_).sum() / max((a & q_).sum(), 1)})
    R = c.csv("10_all.csv", R); c.csv("10_by_method.csv", E); num = ["正类F1", "宏F1", "AP", "精确率", "召回", "误伤率", "绕过率", "改写召回", "正常误伤_改写"]; S = R.groupby(["模型", "方案"], sort=False)[num].agg(["mean", "std"]); S.columns = [f"{a}_{'均值' if b == 'mean' else '标准差'}" for a, b in S.columns]; print(c.csv("10_summary.csv", S.reset_index())[["模型", "方案", "正类F1_均值", "正类F1_标准差", "AP_均值", "绕过率_均值", "绕过率_标准差"]].round(4).to_string()); B = []
    ga = gt[adv.idx.to_numpy()]
    for (fa, a), (fb_, b) in ((("RoBERTa", "raw"), ("RoBERTa", "norm")), (("RoBERTa", "raw"), ("RoBERTa", "aug")), (("RoBERTa", "aug"), ("RoBERTa", "both")), (("TF-IDF", "both"), ("RoBERTa", "both"))):
        nu, de, w = 0., 0., []
        for sd in cfg["seeds"]: A, Z = Q[fa, a, sd], Q[fb_, b, sd]; k = P & A[2] & Z[2]; d = ((~Z[3]).astype(float) - (~A[3]).astype(float)) * k; nu = nu + d; de = de + k.astype(float); w.append(d.sum() / max(k.sum(), 1))
        d, lo, hi = boot_ratio(nu, de, ga, cfg["bootstrap"]); w = np.array(w); B.append({"对照": f"{fa} {CN[a]}", "方案": f"{fb_} {CN[b]}", "绕过率差": d, "95%下": lo, "95%上": hi, "更低的种子数": int((w < 0).sum()), "种子数": len(w), "结论": "可靠更低" if hi < 0 and (w < 0).all() else "可靠更高" if lo > 0 and (w > 0).all() else "分不出"})
    print(c.csv("10_paired.csv", B).round(4).to_string()); finish(c, "t10 文字第二轮", t0)


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/content_review/text2.json"); main(ap.parse_args().config)
