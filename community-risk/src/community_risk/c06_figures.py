# -*- coding: utf-8 -*-
"""由结果 CSV 画图（中文）。"""
import json, sys, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; SUB = "#6b6b6b"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Noto Serif CJK SC"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150, "axes.axisbelow": True})
from cm_lib import *


def main(cfgp):
    t0 = time.time(); c = Ctx(cfgp); o = c.res / "figures"; o.mkdir(exist_ok=True); sv = lambda n: (plt.tight_layout(), plt.savefig(o / n), plt.close()); T = pd.read_csv(c.res / "02_tabular_summary.csv"); T = T[T.设定 == "用户隔离"]
    f, a = plt.subplots(figsize=(8, 4.2)); y = np.arange(len(T))[::-1]; a.barh(y, T.AP_均值, xerr=T.AP_标准差, height=.6, color=[C[1] if m == "LGB +度数+邻域属性" else C[0] for m in T.模型], error_kw=dict(ecolor=SUB, lw=1)); a.set_yticks(y, T.模型); a.tick_params(length=0); a.set_xticks([]); a.spines["bottom"].set_visible(False)
    for i, v, s in zip(y, T.AP_均值, T.AP_标准差): a.text(v + s + .008, i, f"{v:.3f} ± {s:.3f}", va="center", fontsize=9)
    a.set_xlim(0, T.AP_均值.max() * 1.25); a.set_title("用户隔离切分的 AP（5 个切分均值 ± 标准差）"); sv("1_关系消融.png")
    q = pd.read_csv(c.res / "04_curve.csv"); f, a = plt.subplots(figsize=(7, 4.4)); a.grid(color="#ececec")
    for i, (m, g) in enumerate(q.groupby("模型", sort=False)): a.plot(g.送审比例 * 100, g.召回 * 100, color=C[i], lw=2, label=m)
    for r in (1, 2, 5): a.axvline(r, color="#c9c9c9", lw=1, ls=":")
    a.legend(frameon=False, fontsize=9); a.set_xlabel("送审比例（%）"); a.set_ylabel("找回的被过滤评论（%）"); a.set_title("审核预算曲线（切分 0，用户隔离）"); sv("2_预算曲线.png")
    G = json.loads((c.res / "04_local_graph.json").read_text(encoding="utf-8")); N = G["节点"]; rg = np.random.default_rng(3); grp = {0: "中心"}; E = G["边"]
    for i, j, r in E:
        if j == 0: grp.setdefault(i, r)
    ang = {"rur": (100, 260), "rsr": (-60, 60), "rtr": (60, 100)}; pos = {0: (0, 0)}
    for r in ("rur", "rsr", "rtr"):
        ns = [i for i, v in grp.items() if v == r]
        for k, i in enumerate(ns): lo, hi = {"rur": (130, 230), "rsr": (-70, 10), "rtr": (25, 100)}[r]; t = np.deg2rad(lo + (hi - lo) * (k + .5) / max(len(ns), 1)); pos[i] = (np.cos(t), np.sin(t))
    f, a = plt.subplots(figsize=(6.4, 5.4)); done = set()
    for i, j, r in E:
        if i in pos and j in pos: k = ("rur", "rsr", "rtr").index(r); a.plot(*zip(pos[i], pos[j]), color=C[k], lw=2 if j == 0 else .7, alpha=1 if j == 0 else .3, label=CN[r] if j == 0 and r not in done else None, zorder=1); done |= {r} if j == 0 else set()
    for n in N:
        if n["id"] in pos: x = pos[n["id"]]; a.scatter(*x, s=260, marker="s" if n["标签"] else "o", color="white", edgecolor="#1f1f1f", zorder=3); a.text(*x, f"{n['分']:.2f}", ha="center", va="center", fontsize=7, zorder=4)
    a.axis("off"); a.legend(frameon=False, loc="lower left", fontsize=9); a.set_title("匿名局部关系图（中心为送审评论，数字=模型分；方块=事后被平台过滤）", fontsize=10); sv("3_局部关系图.png"); c.time("c06 图表", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
