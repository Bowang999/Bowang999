# -*- coding: utf-8 -*-
"""核对旧结果：数据条数、预测与标签对齐、F1 重算、绕过率分母、精确率从 95% 掉到 77% 的拆解。"""
import hashlib, json, time
from ct_lib import *


def main():
    t0 = time.time(); c = Ctx(); D = old_data(); R = ROOT / "results"; rows = []; tr, dv, te = D["train"], D["dev"], D["test"]
    for k, d in D.items(): rows.append({"集合": k, "条数": len(d), "冒犯率": d.label.mean(), "完全重复文本": int(d.text.duplicated().sum()), **{f"{t}条数": int((d.topic == t).sum()) for t in ("race", "region", "gender")}, **{f"{t}冒犯率": d.label[d.topic == t].mean() for t in ("race", "region", "gender")}})
    c.csv("01_data.csv", rows)
    A = pd.concat([d.assign(s=k) for k, d in D.items()], ignore_index=True); g = clusters(A.text, c.cfg["near_dup_jaccard"]); np.save(c.cache / "clusters.npy", g); A["g"] = g; seen = set(A.g[A.s == "train"]); seen2 = seen | set(A.g[A.s == "dev"])
    leak = {"测试集与训练集近重复条数": int(A.g[A.s == "test"].isin(seen).sum()), "测试集与训练或开发近重复条数": int(A.g[A.s == "test"].isin(seen2).sum()), "开发集与训练集近重复条数": int(A.g[A.s == "dev"].isin(seen).sum()), "近重复口径": f"归一化后字符3-gram Jaccard≥{c.cfg['near_dup_jaccard']} 的连通分量"}
    out, keep = [], ~A.g[A.s == "test"].isin(seen2).to_numpy()
    for tag in ("raw", "robust"):
        z = np.load(R / f"probs_bert_{tag}.npz"); J = json.loads((R / f"s02_bert_{tag}.json").read_text(encoding="utf-8")); al = bool((z["test_y"] == te.label).all() and (z["dev_y"] == dv.label).all()); t = float(z["threshold"]); r = report(te.label, z["test"], t)
        out.append({"模型": f"RoBERTa {tag}", "口径": "官方测试集", "预测与标签逐条对齐": al, **r, "旧报告F1": J["test"]["f1"], "与旧报告一致": abs(J["test"]["f1"] - r["正类F1"]) < 1e-9}); out.append({"模型": f"RoBERTa {tag}", "口径": "去掉与训练/开发近重复", **report(te.label[keep], z["test"][keep], t)})
        for tp in ("race", "region", "gender"): m = (te.topic == tp).to_numpy(); out.append({"模型": f"RoBERTa {tag}", "口径": f"话题 {tp}", **report(te.label[m], z["test"][m], t)})
    c.csv("01_old_recheck.csv", out)
    # 绕过率：旧脚本没有缓存改写样本的逐条分数，只能用旧报告的分组汇总核对加总
    ev = []
    for tag in ("raw", "robust"):
        a = json.loads((R / f"s02_bert_{tag}.json").read_text(encoding="utf-8"))["adversarial"]; hit = {m: round(v["recall_orig"] * v["n_offensive"]) for m, v in a.items()}; mis = {m: round(v["evasion_rate"] * hit[m]) for m, v in a.items()}; s = [m for m in a if m != "ALL"]
        for m in a: ev.append({"模型": f"RoBERTa {tag}", "改写": m, "违规改写条数": a[m]["n_offensive"], "原文能抓到(分母)": hit[m], "改写后漏掉(分子)": mis[m], "绕过率": mis[m] / hit[m], "状态": "旧报告记录，由比例反推计数"})
        assert sum(hit[m] for m in s) == hit["ALL"] and sum(mis[m] for m in s) == mis["ALL"]
    c.csv("01_old_evasion.csv", ev)
    # 95% → 77%：类别比例变化 vs 条件误差变化
    z = np.load(R / "probs_bert_robust.npz"); S = json.loads((R / "s05_decision.json").read_text(encoding="utf-8"))["content"]; th = S["t_high"]; f = lambda y, p: (float((p >= th)[y == 1].mean()), float((p >= th)[y == 0].mean()), float(y.mean())); a, b = f(z["dev_y"], z["dev"]), f(z["test_y"], z["test"]); pr = lambda t, q, w: w * t / (w * t + (1 - w) * q)
    c.csv("01_precision_drop.csv", [{"情形": "开发集实际", "TPR": a[0], "FPR": a[1], "冒犯率": a[2], "自动处置精确率": pr(*a)}, {"情形": "只换成测试集的冒犯率", "TPR": a[0], "FPR": a[1], "冒犯率": b[2], "自动处置精确率": pr(a[0], a[1], b[2])}, {"情形": "再换成测试集的召回", "TPR": b[0], "FPR": a[1], "冒犯率": b[2], "自动处置精确率": pr(b[0], a[1], b[2])}, {"情形": "再换成测试集的误伤率=测试集实际", "TPR": b[0], "FPR": b[1], "冒犯率": b[2], "自动处置精确率": pr(*b)}])
    # 误伤和漏放集中在哪类内容（官方测试集细分标签；只作诊断，不用于训练或调参）
    raw = pd.read_csv(ROOT / "data/COLD/COLDataset/test.csv"); assert (raw.label.to_numpy() == te.label.to_numpy()).all(); fg = raw["fine-grained-label"].to_numpy(); FG = {0: "正常：其他", 3: "正常：反偏见/反歧视", 1: "冒犯：攻击个人", 2: "冒犯：攻击群体"}; q = []
    for tag in ("raw", "robust"):
        z = np.load(R / f"probs_bert_{tag}.npz"); hit = z["test"] >= float(z["threshold"])
        for k, nm in FG.items(): m = fg == k; q.append({"模型": f"RoBERTa {tag}", "细分类": nm, "条数": int(m.sum()), "被判冒犯": int(hit[m].sum()), "判为冒犯的比例": hit[m].mean(), "性质": "误伤率" if k in (0, 3) else "召回"})
    print(c.csv("01_finegrained.csv", q).to_string())
    L = json.loads((R / "s03_llm.json").read_text(encoding="utf-8")); ix = np.array(L["sample_idx"]); ok = te.label[ix].mean()
    c.save("01_audit.json", {**leak, "Qwen子集": {"条数": len(ix), "冒犯率": ok, "说明": "按标签均衡抽样，冒犯率 50% ≠ 测试集 39.6%；旧文件只存汇总，没有逐条输出，不能用于分流重放", "Qwen旧报告F1": L["clean_sample"]["f1"], "RoBERTa同样本F1": report(te.label[ix], z["test"][ix], float(z["threshold"]))["正类F1"]},
        "测试集已被旧实验看过": True, "sha256": {k: hashlib.sha256((ROOT / f"data/COLD/COLDataset/{k}.csv").read_bytes()).hexdigest() for k in D}}); c.time("t01 核对", t0)
    print(json.dumps(leak, ensure_ascii=False)); print(pd.read_csv(c.res / "01_old_recheck.csv")[["模型", "口径", "n", "正类F1", "AP", "误伤率"]].to_string()); print(pd.read_csv(c.res / "01_precision_drop.csv").to_string())


if __name__ == "__main__": main()
