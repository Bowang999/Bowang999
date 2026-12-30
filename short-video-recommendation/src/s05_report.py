# -*- coding: utf-8 -*-
"""第 5 步：由结果 CSV 生成图表与失败案例。图里的每个数都来自 results/<run_id>/ 下的文件。"""
import os, subprocess, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from common import ROOT, Ctx, Step, parse

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; INK, SUB = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Noto Serif CJK SC"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150, "axes.axisbelow": True})


def hbar(ax, names, vals, fmt, color=C[0], hi=None, err=None):
    y = np.arange(len(names))[::-1]; ax.barh(y, vals, height=.6, color=[C[1] if n == hi else color for n in names], xerr=err, error_kw=dict(ecolor=SUB, lw=1)); ax.set_yticks(y, names); ax.tick_params(length=0); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); e = np.zeros(len(vals)) if err is None else np.asarray(err)[1]
    for i, v, q in zip(y, vals, e): ax.text(v + q + max(vals) * .015, i, fmt(v), va="center", fontsize=9)
    ax.set_xlim(min(0, min(vals)), max(np.asarray(vals) + e) * 1.18)


def main(ctx):
    r = ctx.res; R = lambda f: pd.read_csv(r / f); out = r / "figures"; out.mkdir(exist_ok=True); sv = lambda n: (plt.tight_layout(), plt.savefig(out / n), plt.close())
    d = R("02_recall_test.csv").set_index("方案"); k = ["热门", "ItemCF", "作者", "双塔", "双塔-仅ID", "双塔-仅内容", "多路融合"]; f, a = plt.subplots(figsize=(7.2, 3.6)); hbar(a, k, d.loc[k, "Recall@100"].to_numpy() * 100, lambda v: f"{v:.2f}%", hi="多路融合"); a.set_title("测试期 Recall@100：单路个性化都不如昨日热门，融合后才超过"); sv("1_召回对比.png")
    p = R("02_by_popularity.csv"); f, a = plt.subplots(figsize=(7.2, 3.2)); hbar(a, p.流行度.tolist(), p.目标数.to_numpy() / 1e4, lambda v: f"{v:.1f} 万（{v*1e4/p.目标数.sum():.0%}）"); a.set_title("用户后来喜欢的视频，此前在日志里曝光过几次"); sv("2_目标流行度.png")
    t = R("03_rank_test.csv").set_index("模型"); k = [m for m in t.index if "#" not in m and m != "全局常数"]; f, a = plt.subplots(figsize=(8, 4.2)); y = np.arange(len(k))[::-1]; g = t.loc[k, "GAUC"].to_numpy(); a.plot(g, y, "o", ms=8, color=C[0]); a.set_yticks(y, k); a.grid(axis="x", color="#ececec"); a.tick_params(length=0)
    for i, v in zip(y, g): a.text(v + .002, i + .18, f"{v:.4f}", fontsize=9)
    a.set_xlim(min(g) - .01, max(g) + .02); a.set_title("曝光排序 GAUC（测试期，按用户曝光量加权）"); sv("3_排序GAUC.png")
    c = R("03_calibration.csv"); f, a = plt.subplots(figsize=(4.4, 4.2)); a.plot([0, 1], [0, 1], color="#c9c9c9", lw=1); a.plot(c.预测, c.实际, "o-", color=C[0], lw=2, ms=8); a.set_xlabel("预测正反馈率"); a.set_ylabel("实际正反馈率"); a.set_title("校准：LGB 全部特征"); a.grid(color="#ececec"); sv("4_校准.png")
    v = R("04_test_all.csv"); b = ctx.load("04_chosen.json"); q = v[v.排序 == b["排序"]]; f, a = plt.subplots(figsize=(6.4, 4.2)); a.plot(q.作者数, q["NDCG@10"] * 100, "o", ms=8, color=C[0]); a.grid(color="#ececec"); done = []
    for x, z, n in zip(q.作者数, q["NDCG@10"] * 100, q.重排): dy = 6 + 12 * sum(abs(x - i) < .12 and abs(z - j) < .02 for i, j in done); done.append((x, z)); a.annotate(n + ("  ← 选用" if n == b["重排"] else ""), (x, z), xytext=(6, dy), textcoords="offset points", fontsize=9)
    a.set_xlabel("Top 10 里的不同作者数"); a.set_ylabel("NDCG@10（%）"); a.set_title(f"多样性与相关性（{b['排序']}）"); a.margins(.2); sv("5_重排取舍.png")
    e = R("04b_result.csv"); e = e[e.阶段 == "测试"].set_index("方案")["NDCG@10"]; z = v[(v.排序 == "模型排序") & (v.重排 == "无")]["NDCG@10"].iloc[0]; nm = ["曝光日志训练的排序模型", "召回原序", "候选训练的重排模型", "候选训练的重排模型+作者上限1"]; f, a = plt.subplots(figsize=(7.6, 2.8)); hbar(a, nm, np.array([z, *e.loc[nm[1:]]]) * 100, lambda v: f"{v:.2f}%", hi=nm[2]); a.set_title("端到端 NDCG@10：用召回候选训练，重排才有效"); sv("7_端到端.png")
    m = R("03_random_exposure.csv"); m = m[m.模型 == "LGB-全部(含场景与小时)"]; f, a = plt.subplots(1, 2, figsize=(10, 2.8)); hbar(a[0], m.样本.tolist(), m.正反馈率.to_numpy() * 100, lambda v: f"{v:.1f}%"); a[0].set_title("实际正反馈率"); hbar(a[1], m.样本.tolist(), m.AUC.to_numpy(), lambda v: f"{v:.3f}"); a[1].set_title("同一排序模型的 AUC"); a[1].set_yticklabels([]); sv("6_随机曝光诊断.png")
    d0 = ctx.cfg["test_days"][0] + 4; fd = pd.read_csv(ctx.cache / "final_user_day_b.csv"); u = int(fd[(fd.day == d0) & (fd.命中 >= 2)].sort_values("命中").u.iloc[-1]) if ((fd.day == d0) & (fd.命中 >= 2)).any() else 0
    for x, n in ((["--user", str(u)], "demo_活跃用户.txt"), (["--user", "new"], "demo_新用户.txt"), (["--case", "fail"], "demo_失败案例.txt")): subprocess.run([sys.executable, "src/demo.py", "--config", parse().config, "--day", str(d0), "--save", n, *x], cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"}, check=True)


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "05 图表与案例"): main(ctx)
