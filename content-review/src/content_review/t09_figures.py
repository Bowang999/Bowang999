# -*- coding: utf-8 -*-
"""由结果 CSV 画图（中文）。"""
import time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; SUB = "#6b6b6b"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Noto Serif CJK SC"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150, "axes.axisbelow": True})
from ct_lib import *


def main():
    t0 = time.time(); c = Ctx(); o = c.res / "figures"; o.mkdir(exist_ok=True); sv = lambda n: (plt.tight_layout(), plt.savefig(o / n), plt.close()); R = lambda f: pd.read_csv(c.res / f)
    e = R("02_evasion_mean.csv"); CNM = {"insert_symbol": "插符号", "homophone": "同音字", "pinyin": "拼音", "split_char": "拆字", "ALL": "合计"}; V = ["原始", "仅归一化", "仅增强", "归一化+增强"]; f, a = plt.subplots(figsize=(8.4, 4)); a.grid(axis="y", color="#ececec")
    for i, v in enumerate(V): d = e[e.方案 == v].set_index("改写").loc[list(CNM)]; x = np.arange(5) + (i - 1.5) * .2; a.bar(x, d.绕过率 * 100, .18, color=C[i], label=v); [a.text(p, q + 1, f"{q:.0f}", ha="center", fontsize=8) for p, q in zip(x, d.绕过率 * 100)]
    a.set_xticks(range(5), CNM.values()); a.set_ylabel("绕过率（%）"); a.legend(frameon=False, fontsize=9, ncol=4, loc="upper right"); a.set_ylim(0, 100); a.set_title("TF-IDF 模型：防拼音和同音字靠增强，防插符号靠归一化"); sv("1_鲁棒性消融.png")
    if (c.res / "07_bert_evasion.csv").exists():
        e = R("07_bert_evasion.csv"); N = {"raw": "原始", "norm": "仅归一化", "aug": "仅增强", "both": "归一化+增强"}; f, a = plt.subplots(figsize=(8.4, 4)); a.grid(axis="y", color="#ececec")
        for i, v in enumerate(N): d = e[e.方案 == v].set_index("改写").loc[list(CNM)]; x = np.arange(5) + (i - 1.5) * .2; a.bar(x, d.绕过率 * 100, .18, color=C[i], label=N[v]); [a.text(p, q + 1, f"{q:.0f}", ha="center", fontsize=8) for p, q in zip(x, d.绕过率 * 100)]
        a.set_xticks(range(5), CNM.values()); a.set_ylabel("绕过率（%）"); a.legend(frameon=False, fontsize=9, ncol=4, loc="upper right"); a.set_ylim(0, 100); a.set_title("RoBERTa：防绕过几乎全靠数据增强"); sv("5_RoBERTa鲁棒性消融.png")
    q = R("01_finegrained.csv"); q = q[q.模型 == "RoBERTa robust"]; f, a = plt.subplots(figsize=(7.4, 2.8)); y = np.arange(4)[::-1]; a.barh(y, q.判为冒犯的比例 * 100, height=.6, color=[C[0], C[1], C[0], C[0]]); a.set_yticks(y, [f"{n}（{k} 条）" for n, k in zip(q.细分类, q.条数)]); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0); [a.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9) for i, v in zip(y, q.判为冒犯的比例 * 100)]; a.set_xlim(0, 105); a.set_title("被判为冒犯的比例：反歧视言论被大量误伤"); sv("6_误伤集中在反歧视言论.png")
    M = "RoBERTa 仅增强(新)" if "RoBERTa 仅增强(新)" in set(R("04_triage.csv").模型) else "RoBERTa robust(旧模型)"; b = R("03_reliability.csv"); b = b[b.模型 == M]; f, ax = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for a, s, t in zip(ax, ("hold", "test"), ("同源留出集：校准有效", "官方测试集：仍然偏高")):
        a.plot([0, 1], [0, 1], color="#c9c9c9", lw=1); a.grid(color="#ececec")
        for i, k in enumerate(("未校准", "Platt")): d = b[(b.评估集 == s) & (b.校准 == k)]; a.plot(d.预测, d.实际, "o-", color=C[i], lw=2, ms=6, label=k)
        a.set_title(t); a.set_xlabel("预测概率"); a.set_ylabel("实际冒犯比例"); a.legend(frameon=False)
    sv("2_可靠性图.png")
    d = R("04_triage.csv"); d = d[d.模型 == M]; b0 = d[d.策略 == "只用小模型"].iloc[0]; f, ax = plt.subplots(1, 2, figsize=(9.4, 4))
    for a, k in zip(ax, ("漏放每万条", "误伤每万条")):
        a.grid(axis="y", color="#ececec")
        for i, s in enumerate(("随机", "最高风险优先", "边界不确定优先", "边界(放行侧)")): q = d[d.策略 == s]; a.plot([0, *q.人审比例 * 100], [b0[k], *q[k]], "o-", lw=2, ms=6, color=C[i], label=s)
        a.set_ylim(0); a.set_xlabel("人工复核比例（%）"); a.set_title(k + "（假设人工全对）")
    ax[0].legend(frameon=False, fontsize=9); sv("3_同预算分流.png")
    p = R("01_precision_drop.csv"); f, a = plt.subplots(figsize=(7.4, 2.8)); y = np.arange(4)[::-1]; a.barh(y, p.自动处置精确率 * 100, height=.6, color=C[0]); a.set_yticks(y, p.情形); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0); [a.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9) for i, v in zip(y, p.自动处置精确率 * 100)]; a.set_xlim(0, 110); a.set_title("自动处置精确率为什么从 95% 掉到 77%"); sv("4_精确率下降拆解.png"); c.time("t09 图表", t0)


if __name__ == "__main__": main()
