# -*- coding: utf-8 -*-
"""汇总显卡部分：RoBERTa 2×2 鲁棒性；同样本、同预算下的“小模型 → Qwen → 人工”分流。缺哪个文件就跳过哪部分并写明。"""
import json, time
from ct_lib import *
from perturb import METHODS
from t04_triage import outcome, pick


def main():
    t0 = time.time(); c = Ctx(); cfg = c.cfg; te = old_data()["test"]; y = te.label.to_numpy(); g = np.load(c.cache / "clusters.npy")[-len(te):]; st = {}
    F = {v: c.cache / f"bert_{v}.npz" for v in ("raw", "norm", "aug", "both")}
    if all(f.exists() for f in F.values()):
        adv = pd.read_csv(ROOT / "data/adv_test.csv", usecols=["idx", "method", "label"]); R, E, H = [], [], {}
        for v, f in F.items():
            z = np.load(f); t = f1_threshold(z["valid_y"], z["valid"]); R.append({"方案": v, "最佳轮": int(z["best_epoch"]), **report(y, z["test"], t)}); a, b = z["adv_orig"] >= t, z["adv_adv"] >= t; H[v] = (a, b)
            for m in METHODS + ["ALL"]: k = np.ones(len(adv), bool) if m == "ALL" else (adv.method == m).to_numpy(); P, N = k & (adv.label == 1), k & (adv.label == 0); E.append({"方案": v, "改写": m, "分母": int((a & P).sum()), "分子": int((a & ~b & P).sum()), "绕过率": (a & ~b & P).sum() / (a & P).sum(), "改写召回": b[P].mean(), "正常误伤_原文": a[N].mean(), "正常误伤_改写": b[N].mean()})
        P = (adv.label == 1).to_numpy(); B = []
        for a, b in (("raw", "norm"), ("raw", "aug"), ("aug", "both"), ("raw", "both")): k = P & H[a][0] & H[b][0]; d, lo, hi = boot_ratio(((~H[b][1]).astype(float) - (~H[a][1]).astype(float)) * k, k.astype(float), g[adv.idx], cfg["bootstrap"]); B.append({"对照": a, "方案": b, "共同正确": int(k.sum()), "绕过率差": d, "95%下": lo, "95%上": hi})
        c.csv("07_bert_clean.csv", R); c.csv("07_bert_evasion.csv", E); c.csv("07_bert_paired.csv", B); print(pd.DataFrame(R).round(4).to_string()); print(pd.DataFrame(E).round(4).to_string()); print(pd.DataFrame(B).round(4).to_string()); st["RoBERTa 2×2"] = "完成"
    else: st["RoBERTa 2×2"] = "未运行，缺 " + "、".join(k for k, f in F.items() if not f.exists())
    f = c.res / "05_llm_items.jsonl"; ids = json.loads((c.res / "04_llm_ids.json").read_text(encoding="utf-8")); L = pd.DataFrame([json.loads(l) for l in f.open(encoding="utf-8")]) if f.exists() else pd.DataFrame()
    if len(L) and set(ids["边界"] + ids["随机"]) <= set(L.行号):
        z = np.load(ROOT / "results/probs_bert_robust.npz"); p, t = z["test"], f1_threshold(z["dev_y"], z["dev"]); L = L.drop_duplicates("行号").set_index("行号"); O = []
        for gname in ("边界", "随机"):
            i = np.array(ids[gname]); l = L.loc[i]; ok = (l.状态 == "正常").to_numpy(); ll = l.label.fillna(-1).astype(int).to_numpy(); O.append({"组": gname, "条数": len(i), "正常输出": ok.mean(), "超时": (l.状态 == "超时或连接错误").mean(), "非法输出": (l.状态 == "非法输出").mean(), "中位秒": l.秒.median(), "P95秒": l.秒.quantile(.95), **{f"Qwen_{k}": v for k, v in report(y[i][ok], ll[ok], .5).items() if k in ("精确率", "召回", "正类F1", "宏F1")}, **{f"小模型_{k}": v for k, v in report(y[i][ok], p[i][ok], t).items() if k in ("精确率", "召回", "正类F1", "宏F1")}})
        c.csv("07_llm_quality.csv", O); q = p.copy(); bd = np.array(ids["边界"]); l = L.loc[bd]; ok = (l.状态 == "正常").to_numpy(); q[bd[ok]] = np.where(l.label[ok].astype(int) == 1, 1.0, 0.0); W = []; w = 1e4 / len(y); mb, fb = outcome(y, p, t, np.zeros(len(y), bool)); W.append({"策略": "只用小模型，无人工无大模型", "人审比例": 0, "漏放每万条": mb * w, "误伤每万条": fb * w}); dis = np.zeros(len(y), bool); dis[bd[ok]] = (p[bd[ok]] >= t) != (l.label[ok].to_numpy() == 1); m0, f0 = outcome(y, q, t, np.zeros(len(y), bool)); W.append({"策略": "边界10%由Qwen改判，无人工", "人审比例": 0, "漏放每万条": m0 * w, "误伤每万条": f0 * w})
        for r in cfg["review_rates"]:
            k = int(np.floor(len(y) * r)); s = np.where(dis, 10 + (1 - np.abs(p - t)), np.where(np.isin(np.arange(len(y)), bd), -5, 0) + (1 - np.abs(p - t))); rv = np.zeros(len(y), bool); rv[np.lexsort((np.arange(len(y)), -s))[:k]] = True
            for nm, sc, rr in (("边界直接送人工(不用Qwen)", p, pick("边界不确定优先", p, t, k)), ("Qwen先判边界，两模型不一致优先送人工", q, rv)): m, e = outcome(y, sc, t, rr); W.append({"策略": nm, "人审比例": r, "漏放每万条": m * w, "误伤每万条": e * w, "送审命中率": y[rr].mean()})
            if True:
                a0 = pick("边界不确定优先", p, t, k); dm = ((y == 1) & (q < t) & ~rv).astype(float) - ((y == 1) & (p < t) & ~a0).astype(float); e, lo, hi = boot_ratio(dm, np.ones(len(y)), g, cfg["bootstrap"]); W[-1].update({"漏放差_对直接送人工": e * 1e4, "95%下": lo * 1e4, "95%上": hi * 1e4})
        fg = pd.read_csv(ROOT / "data/COLD/COLDataset/test.csv")["fine-grained-label"].to_numpy(); FQ = []
        for gname in ("边界", "随机"):
            i = np.array(ids[gname]); l = L.loc[i]; ok = (l.状态 == "正常").to_numpy(); i, h = i[ok], l.label[ok].astype(int).to_numpy()
            for f_, nm in {0: "正常：其他", 3: "正常：反偏见", 1: "冒犯：攻击个人", 2: "冒犯：攻击群体"}.items():
                m = fg[i] == f_
                if m.any(): FQ.append({"组": gname, "细分类": nm, "条数": int(m.sum()), "Qwen判冒犯": int(h[m].sum()), "Qwen比例": h[m].mean(), "小模型判冒犯": int((p[i][m] >= t).sum()), "小模型比例": (p[i][m] >= t).mean()})
        print(c.csv("07_llm_finegrained.csv", FQ).round(3).to_string())
        c.csv("07_llm_triage.csv", W); print(pd.DataFrame(O).round(3).to_string()); print(pd.DataFrame(W).round(1).to_string()); st["Qwen 分流"] = "完成"
    else: st["Qwen 分流"] = f"未完成，已有 {len(L)} / {len(ids['边界']) + len(ids['随机'])} 条"
    c.save("07_status.json", st); print(st); c.time("t07 汇总", t0)


if __name__ == "__main__": main()
