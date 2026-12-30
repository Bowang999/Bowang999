# -*- coding: utf-8 -*-
"""同预算审核分流。小模型给出自动决定；送人工的样本用人工结论替换（人工准确率是假设情景）。
按比例排序＝已知整批再排名（离线理想）；按阈值＝开发期冻结分数线，测试期看实际送审占比。"""
import time
from ct_lib import *
from t03_calib import fitters, sources


def outcome(y, p, t, rev, acc=1.0):
    """返回期望漏放、误伤。人工以 acc 的概率判对。"""
    y = y.astype(bool); a = p >= t; miss = float((y & ~a & ~rev).sum() + (y & rev).sum() * (1 - acc)); wrong = float((~y & a & ~rev).sum() + (~y & rev).sum() * (1 - acc)); return miss, wrong


def pick(kind, p, t, k, seed=0):
    if kind == "随机": s = np.random.default_rng(seed).random(len(p))
    elif kind == "最高风险优先": s = p
    elif kind == "边界不确定优先": s = -np.abs(p - t)
    elif kind == "边界(放行侧)": s = np.where(p < t, p, -1)
    m = np.zeros(len(p), bool); m[np.lexsort((np.arange(len(p)), -s))[:k]] = True; return m


def main():
    t0 = time.time(); c = Ctx(); cfg = c.cfg; te = old_data()["test"]; g = np.load(c.cache / "clusters.npy")[-len(te):]; R, H, Q, E, BB = [], [], [], [], []
    for nm, d in sources(c).items():
        if nm in ("RoBERTa raw(旧模型)", "TF-IDF 原始", "RoBERTa 原始(新)"): continue
        yc, pc = d["cal"]; yh, ph = d["hold"]; y, p = d["test"]; t = f1_threshold(yc, pc); n = len(y); w = 1e4 / n; m0, f0 = outcome(y, p, t, np.zeros(n, bool)); base = dict(模型=nm, 阈值=t); R.append({**base, "策略": "只用小模型", "人审比例": 0, "人审条数": 0, "送审命中率": np.nan, "漏放": m0, "误伤": f0, "漏放每万条": m0 * w, "误伤每万条": f0 * w})
        for r in cfg["review_rates"]:
            k = int(np.floor(n * r)); S = {}
            for kind in ("随机", "最高风险优先", "边界不确定优先", "边界(放行侧)"):
                if kind == "随机": o = [(outcome(y, p, t, pick(kind, p, t, k, s)), y[pick(kind, p, t, k, s)].mean()) for s in range(200)]; m, f, h = np.mean([x[0][0] for x in o]), np.mean([x[0][1] for x in o]), np.mean([x[1] for x in o])
                else: rv = pick(kind, p, t, k); S[kind] = rv; (m, f), h = outcome(y, p, t, rv), y[rv].mean()
                R.append({**base, "策略": kind, "人审比例": r, "人审条数": k, "送审命中率": h, "漏放": m, "误伤": f, "漏放每万条": m * w, "误伤每万条": f * w})
                if kind != "随机":
                    for a in cfg["human_acc"]: mm, ff = outcome(y, p, t, S[kind], a); H.append({**base, "策略": kind, "人审比例": r, "假设人审准确率": a, "漏放每万条": mm * w, "误伤每万条": ff * w})
            for x, z in (("边界不确定优先", "最高风险优先"), ("边界(放行侧)", "边界不确定优先")):
                dm = ((y == 1) & (p < t) & ~S[x]).astype(float) - ((y == 1) & (p < t) & ~S[z]).astype(float); e, lo, hi = boot_ratio(dm, np.ones(n), g, cfg["bootstrap"]); de = ((y == 0) & (p >= t) & ~S[x]).astype(float) - ((y == 0) & (p >= t) & ~S[z]).astype(float); e2, l2, h2 = boot_ratio(de, np.ones(n), g, cfg["bootstrap"]); BB.append({"模型": nm, "人审比例": r, "方案": x, "对照": z, "漏放差每万条": e * 1e4, "漏放差95%下": lo * 1e4, "漏放差95%上": hi * 1e4, "误伤差每万条": e2 * 1e4, "误伤差95%下": l2 * 1e4, "误伤差95%上": h2 * 1e4})
            # 冻结阈值：开发期定边界半径，测试期看实际占比
            rad = np.quantile(np.abs(ph - t), r); rv = np.abs(p - t) <= rad; m, f = outcome(y, p, t, rv); Q.append({**base, "目标人审比例": r, "冻结的边界半径": rad, "留出集实际占比": float((np.abs(ph - t) <= rad).mean()), "测试集实际占比": float(rv.mean()), "超出预算": bool(rv.mean() > r * 1.1), "送审命中率": y[rv].mean(), "漏放每万条": m * w, "误伤每万条": f * w})
        # 自动处置能否达标：开发期满足 95% 精确率的分数线搬到测试集
        o = np.argsort(-pc); pr = np.cumsum(yc[o]) / np.arange(1, len(o) + 1); ok = np.flatnonzero((pr >= cfg["auto_precision"]) & (np.arange(1, len(o) + 1) >= 30)); th = pc[o][ok.max()] if len(ok) else 1.1
        for s, (a, b) in (("校准半", (yc, pc)), ("同源留出", (yh, ph)), ("官方测试集", (y, p))):
            q = b >= th; pp = a[q].mean() if q.any() else np.nan; se = 1.96 * np.sqrt(pp * (1 - pp) / max(q.sum(), 1)); E.append({"模型": nm, "分数线": th, "数据": s, "自动处置占比": q.mean(), "精确率": pp, "95%下": pp - se, "95%上": pp + se, "达到95%": bool(pp >= cfg["auto_precision"]), "正常内容被误伤比例": q[a == 0].mean()})
    T = c.csv("04_triage.csv", R); c.csv("04_human_acc.csv", H); c.csv("04_frozen_threshold.csv", Q); c.csv("04_auto_gate.csv", E); c.csv("04_paired.csv", BB); print(T.drop(columns="阈值").round(3).to_string()); print(pd.DataFrame(Q).round(3).to_string()); print(pd.DataFrame(E).round(3).to_string()); print(pd.DataFrame(BB).round(1).to_string())
    # 大模型送审名单：看标签之前就能算出的冻结规则（鲁棒 RoBERTa 分数离开发期阈值最近的 10% + 同量随机），写 ID 清单
    z = np.load(ROOT / "results/probs_bert_robust.npz"); p, t = z["test"], f1_threshold(z["dev_y"], z["dev"]); k = int(np.floor(len(p) * cfg["llm_rate"])); bd = np.flatnonzero(pick("边界不确定优先", p, t, k)); rd = np.sort(np.random.default_rng(cfg["seed"]).choice(np.setdiff1d(np.arange(len(p)), bd), 300, replace=False)); c.save("04_llm_ids.json", {"规则": f"旧鲁棒 RoBERTa 测试分数距开发期 F1 阈值 {t:.2f} 最近的 {k} 条，另从其余样本随机抽 300 条；未使用标签", "边界": bd.tolist(), "随机": rd.tolist()}); c.time("t04 分流", t0)


if __name__ == "__main__": main()
