# -*- coding: utf-8 -*-
"""第 10 步：由第 6–9 步的结果表自动画图。"""
import numpy as np
import pandas as pd

from fraud_lib import OUT, json
from plot_style import *

R = lambda n: pd.read_csv(OUT / n)
NAME = {"L0": "LightGBM 原始字段", "L1": "LightGBM + 严格历史", "L1a": "　去掉日期锚点", "L1w": "　加权损失", "Lold": "　旧版特征定义", "L0k": "LightGBM 只用含义明确字段", "MLP": "神经网络，无序列", "IF": "Isolation Forest（无监督）"}


def sv(f, n):
    f.tight_layout()
    f.savefig(OUT / n)
    plt.close(f)


def main():
    ch = json.load(open(OUT / "07_chosen.json", encoding="utf-8"))
    k = ch["best_seq_k"]
    nm = dict(NAME, **{f"GRU{k}": f"GRU（最近 {k} 笔）", f"TFM{k}": f"Transformer（最近 {k} 笔）", "FUSE_L1+GRU+TFM": "融合：LightGBM+GRU+Transformer"})
    f, ax = plt.subplots(figsize=(11, 3.6))
    flow(ax, [(0, 0, "交易流", "59 万笔，按时间排序\n并列时间戳成批处理", 0), (1, 0, "历史状态", "只看严格更早的事件\n1h / 24h / 7d 窗口", 0), (2, 0, "打分", "LightGBM 主模型\nGRU、Transformer 对照", 0), (3, 0, "校准", "校准期前半拟合\n后半选方法和阈值", 0),
              (3, 1, "期望成本", "放行 / 人审 / 拦截\n按金额和概率比较", 1), (2, 1, "名额控制", "每日审核上限\n用完走备用动作", 1), (1, 1, "处置与原因", "成本 + 特征贡献\n重复请求结果不变", 1), (0, 1, "核对与监控", "离线在线一致性\n分周漂移", 2)])
    sv(f, "fig1_flow.png")
    A = R("07_ablation.csv")
    A = A[(A.segment == "test") & A.model.isin(nm)].sort_values("ap")
    f, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([nm[m] for m in A.model], A.ap, color=[C[0] if m == "L1" else "#9dc8f7" if m.startswith(("L", "I")) else C[1] for m in A.model], height=.66)
    for i, v in enumerate(A.ap):
        ax.text(v + .005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, .58); ax.grid(axis="y", visible=False)
    ax.set_xlabel("平均精确率 AP（测试期 118,108 笔，欺诈率 3.44%）")
    ax.set_title("序列模型没有超过带历史特征的 LightGBM")
    sv(f, "fig2_ablation.png")
    G = R("07_groups.csv")
    order = ["没有 uid", "新 uid（无历史）", "历史 1-4 笔", "历史 5 笔以上", "历史 20 笔以上"]
    G = G[G.group.isin(order)]
    f, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(("L0", "L1", f"GRU{k}")):
        z = G[G.model == m].set_index("group").ap.reindex(order)
        ax.bar(np.arange(len(order)) + (i - 1) * .27, z, .25, color=C[i], label=nm[m])
    n = G[G.model == "L1"].set_index("group").n.reindex(order).fillna(0)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{o}\n{int(v):,} 笔" for o, v in n.items()])
    ax.set_ylabel("AP"); ax.set_title("历史特征的增益集中在有历史的用户，对新用户没有帮助"); ax.legend()
    sv(f, "fig3_history_groups.png")
    D = R("08_capacity_quality.csv")
    f, ax = plt.subplots(figsize=(8, 4.2))
    for i, ((se, sp), z) in enumerate(D.groupby(["review_sensitivity", "review_specificity"])):
        ax.plot(z.capacity_share * 100, z.cost_per_10k / 1e4, color=C[i], marker="o", ms=5, label=f"人审灵敏度 {se:.0%}，特异度 {sp:.0%}")
    ax.set_xlabel("每日人审上限（占日均交易的 %）"); ax.set_ylabel("每万笔期望成本（万美元）"); ax.set_title("人审名额有用，但审核质量同样重要（成本为假设）"); ax.legend()
    sv(f, "fig4_capacity_cost.png")
    S = R("08_cost_sensitivity.csv")
    f, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(S))
    for i, (c, l) in enumerate((("tier_policy", "三档固定阈值"), ("cost_policy", "按金额算期望成本"))):
        ax.bar(x + (i - .5) * .36, S[c] / 1e4, .34, color=C[1 - i], label=l)
    ax.set_xticks(x); ax.set_xticklabels(S.scenario, fontsize=9); ax.set_ylabel("每万笔期望成本（万美元）"); ax.set_title("换一组成本假设，按金额决策仍然更省"); ax.legend()
    sv(f, "fig5_cost_sensitivity.png")
    W = R("08_weekly_drift.csv")
    V = R("07_weekly.csv")
    V = V[V.model == "L1"]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(W.week, W.actual_fraud * 100, color=C[2], marker="o", ms=5, label="实际欺诈率"); ax[0].plot(W.week, W.predicted * 100, color=C[1], marker="o", ms=5, label="校准后的预测"); ax[0].set_ylim(0, 5); ax[0].set_ylabel("%"); ax[0].set_title("欺诈率水平：预测与实际"); ax[0].legend(loc="lower right")
    ax[1].plot(V.week, V.ap, color=C[0], marker="o", ms=5); ax[1].set_ylim(0, .7); ax[1].set_ylabel("AP"); ax[1].set_title("主模型分周 AP")
    for a in ax:
        a.set_xlabel("第几周（最后一周不足 7 天）")
    sv(f, "fig6_weekly.png")
    print("6 张图已生成")


if __name__ == "__main__":
    main()
