# -*- coding: utf-8 -*-
"""由结果表自动画图，并输出一个可以手算核对的样例。"""
import numpy as np
import pandas as pd

from common import *
from evaluate import LABEL
from plot_style import *

R = lambda n, d=RES: pd.read_csv(d / n)


def sv(f, n):
    f.tight_layout(); f.savefig(FIG / n); plt.close(f)


def worked_example():
    """取“图信息带来增量”的案例：列出相关历史交易，逐项数出特征，并与特征表核对。"""
    from evaluate import pick_rows
    from features import SNAP, load
    c = R("04_case_review.csv")
    c = c[c.case.str.startswith("图")]
    if not len(c):
        return None
    row = int(c.transaction_id.iloc[0].split("-")[-1])
    d, codes, nodes = load()
    q = pd.read_parquet(WORK / "q.parquet", columns=["row"])
    j = int(np.flatnonzero(q.row == row)[0])
    a = d[d.row == row].iloc[0]
    s_, t_, T = int(a.src), int(a.dst), int(a.t)
    snap = T // SNAP * SNAP
    h = d[d.t < T]
    ach = codes["formats"].index("ACH")
    g = h[(h.t < snap) & (h.fmt == ach) & (h.src != h.dst)]
    E = set(map(tuple, g[["src", "dst"]].drop_duplicates().to_numpy()))
    out, inn = g[g.src == t_].dst.unique(), g[g.dst == s_].src.unique()
    paths = [(x, y) for x in out for y in inn if (x, y) in E and x != s_ and y != t_ and x != y]
    X = pd.concat([pick_rows("feat_AB.parquet", [j]), pick_rows(f"feat_C_{json.load(open(RES/'03_chosen.json'))['network_window_h']}h.parquet", [j])], axis=1).iloc[0]
    L = [("此前同一付款方付给同一收款方的笔数 pair_n", int(((h.src == s_) & (h.dst == t_)).sum()), X.pair_n), ("付款方此前转出笔数 s_out_n", int((h.src == s_).sum()), X.s_out_n), ("付款方此前转入笔数 s_in_n", int((h.dst == s_).sum()), X.s_in_n),
         ("收款方此前转入笔数 d_in_n", int((h.dst == t_).sum()), X.d_in_n), ("快照内 ACH：付款方的上游账户数 ach_s_fanin", len(inn), X.ach_s_fanin), ("快照内 ACH：收款方的下游账户数 ach_d_fanout", len(out), X.ach_d_fanout), ("快照内 ACH：收款方→x→y→付款方 的路径数 ach_cycle4", len(paths), X.ach_cycle4)]
    W = pd.DataFrame(L, columns=["item", "counted_by_hand_rule", "feature_table"])
    W["match"] = np.isclose(W.counted_by_hand_rule, W.feature_table)
    save_csv(W, "07_worked_example.csv")
    keep = pd.concat([g[(g.src == t_) & g.dst.isin([p[0] for p in paths])]] + [g[(g.src == x) & (g.dst == y)] for x, y in paths] + [g[(g.dst == s_) & g.src.isin([p[1] for p in paths])]]).drop_duplicates("row")
    tb = lambda z, r_: z.assign(role=r_, time=lambda v: (T_START + pd.to_timedelta(v.t, unit="min")).dt.strftime("%Y-%m-%d %H:%M"), from_account=lambda v: nodes.to_numpy()[v.src], to_account=lambda v: nodes.to_numpy()[v.dst], currency=lambda v: np.array(codes["currencies"])[v.cur_paid], transaction_id=lambda v: NAME + "-" + v.row.astype(str))[["role", "transaction_id", "time", "from_account", "to_account", "amt_paid", "currency"]]
    ex = pd.concat([tb(d[d.row == row], "目标交易"), tb(keep, "环路上的历史 ACH"), tb(g[g.dst == s_].drop_duplicates("src", keep="last"), "快照内付款方的 ACH 上游（每个对手取最近一笔）"), tb(g[g.src == t_].drop_duplicates("dst", keep="last"), "快照内收款方的 ACH 下游（每个对手取最近一笔）")])
    save_csv(ex, "07_worked_example_edges.csv")
    print(W.to_string()); print(ex.to_string())
    # 局部资金网络：环路 + 双方各自最近的 ACH 对手
    import networkx as nx
    z = pd.concat([keep, g[(g.src == s_) | (g.dst == s_)].tail(5), g[(g.src == t_) | (g.dst == t_)].tail(5)]).drop_duplicates("row")
    G = nx.DiGraph(); G.add_edges_from(z[["src", "dst"]].to_numpy().tolist()); G.add_edge(s_, t_)
    pos = nx.spring_layout(G, seed=4, k=1.1)
    f, ax = plt.subplots(figsize=(8, 5.4)); ax.axis("off")
    ring = {(t_, x) for x, _ in paths} | set(paths) | {(y, s_) for _, y in paths}
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=520, node_color=[C[1] if n == s_ else C[2] if n == t_ else "#d6d6d6" for n in G])
    o = [e for e in G.edges if e not in ring and e != (s_, t_)]
    for E_, col, w in ((o, "#b0b0b0", 1), (list(ring), C[0], 2.2), ([(s_, t_)], C[1], 2.6)):
        nx.draw_networkx_edges(G, pos, edgelist=E_, ax=ax, edge_color=col, width=w, node_size=520, connectionstyle="arc3,rad=0.08", arrowsize=14)
    ids = {n: chr(65 + i) for i, n in enumerate([s_, t_] + [n for n in G if n not in (s_, t_)])}
    nx.draw_networkx_labels(G, pos, ids, ax=ax, font_size=9)
    for col, l in ((C[1], "目标交易：A（付款方）→ B（收款方）"), (C[0], "此前已有的 ACH 环路：B → … → A"), ("#b0b0b0", "双方最近的其他 ACH 往来")):
        if ring or col != C[0]:
            ax.plot([], [], color=col, lw=2.5, label=l)
    ax.legend(loc="lower left"); ax.set_title(f"局部资金网络：{NAME}-{row}（只画快照截止前的边）"); sv(f, "fig5_local_network.png")


def main():
    f, ax = plt.subplots(figsize=(11, 3.6))
    flow(ax, [(0, 0, "交易表", "银行|账号 = 节点\n保留前导零和重复交易", 0), (1, 0, "时间切分", "1 日只作历史\n2–6 / 7 / 8–10 日", 0), (2, 0, "历史与网络特征", "历史：严格早于 t\n网络：6 小时快照", 0), (3, 0, "四层模型", "属性 → 历史\n→ 网络 → 图神经网络", 0),
              (3, 1, "每日告警", "固定 500 笔/天\n冻结主模型", 1), (2, 1, "只读工具", "看不到标签和未来\n白名单 + 上限", 1), (1, 1, "调查助手", "规则模板\n或本地大模型", 1), (0, 1, "逐条核验", "错引用移除并降级\n交人工复核", 2)])
    sv(f, "fig1_flow.png")
    # 图构建示意
    f, ax = plt.subplots(figsize=(10, 2.9)); ax.set_ylim(-1.1, 1.5); ax.set_xlim(0, 10.2); ax.grid(False); ax.spines["left"].set_visible(False); ax.set_yticks([])
    for a, b, c, l in ((0, 1, "#d6d6d6", "只作历史"), (1, 6, C[0], "训练 2–6 日"), (6, 7, C[3], "验证 7 日"), (7, 10, C[1], "测试 8–10 日")):
        ax.barh(.9, b - a, left=a, height=.34, color=c); ax.text((a + b) / 2, .9, l, ha="center", va="center", fontsize=9, color="white" if c in (C[0], C[1]) else INK)
    t0, s0 = 8.40, 8.25
    ax.barh(.1, s0, left=0, height=.3, color="#cce3fd"); ax.text(s0 / 2, .1, "消息传递与网络特征：只用快照截止前的边", ha="center", va="center", fontsize=9)
    ax.barh(-.4, t0, left=0, height=.3, color="#cce3fd"); ax.text(t0 / 2, -.4, "账户历史特征：只用严格早于 t 的交易", ha="center", va="center", fontsize=9)
    ax.axvline(t0, ymin=.1, ymax=.62, color=C[1], lw=2); ax.text(t0 + .06, -.85, "目标交易 t（当前边只进解码器）", fontsize=9)
    ax.set_xticks(range(11)); ax.set_xticklabels([f"{i+1}日" if i < 10 else "" for i in range(11)], ha="left"); ax.set_title("按时间划分的图构建示意（2022 年 9 月）"); sv(f, "fig2_time_split.png")
    sets = [(n, ROOT / "results" / n) for n in dict.fromkeys([NAME, "HI-Small", "LI-Small"]) if (ROOT / "results" / n / "02_ablation.csv").exists() and (n == NAME or NAME != "demo")]
    M = ["A_LGB", "B_LGB", "C_LGB_0h", "M_mlp", "D_sage", "D_gat", "F_C+D"]
    f, ax = plt.subplots(1, len(sets), figsize=(5.6 * len(sets) + 1, 4), squeeze=False, sharey=False)
    for a, (n, d) in zip(ax[0], sets):
        z = R("02_ablation.csv", d); z = z[(z.segment == "test") & z.model.isin(M)].set_index("model").ap.reindex([m for m in M if m in set(z.model)])[::-1]
        a.barh([LABEL[m] for m in z.index], z, color=[C[1] if m.startswith("D") else C[2] if m.startswith("F") else "#9dc8f7" if m[0] in "AM" else C[0] for m in z.index], height=.64)
        for i, v in enumerate(z): a.text(v + z.max() * .01, i, f"{v:.3f}", va="center", fontsize=9)
        a.set_xlim(0, z.max() * 1.14); a.grid(axis="y", visible=False); a.set_title(f"{n} 测试期 AP"); a.set_xlabel("平均精确率")
    sv(f, "fig3_ablation.png")
    q = pd.read_parquet(WORK / "q.parquet", columns=["y", "split", "day"]); te = (q.split == 3).to_numpy(); y, day = q.y.to_numpy()[te], q.day.to_numpy()[te]
    ks = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000] if NAME != "demo" else [2, 5, 10, 20]
    f, ax = plt.subplots(figsize=(7.6, 4.3))
    for i, m in enumerate([m for m in ("B_LGB", "C_LGB_0h", "D_sage") if (WORK / f"pred_{m}.npy").exists()]):
        p = np.load(WORK / f"pred_{m}.npy")[te]; r = []
        for k in ks:
            t = daily_topk(y, p, day, k); r.append(t.hits.sum() / t.positives.sum())
        ax.plot(ks, np.array(r) * 100, color=C[i], marker="o", ms=5, label=LABEL[m])
    ax.set_xlabel("每日告警数"); ax.set_ylabel("洗钱交易召回率（%）"); ax.set_title(f"{NAME}：告警预算与召回"); ax.legend(loc="lower right"); sv(f, "fig4_budget_recall.png")
    worked_example()
    A = [(n, RES / f"06_agent_{n}_cases.csv") for n in ("template", "llm") if (RES / f"06_agent_{n}_cases.csv").exists()]
    if len(A) == 2:
        a, b = (pd.read_csv(p).set_index("case") for _, p in A)
        j = a.join(b, lsuffix="_template", rsuffix="_llm", how="inner")
        save_csv(j.reset_index()[["case", "stratum_template", "status_template", "status_llm", "facts_ok_template", "facts_ok_llm", "key_covered_template", "key_covered_llm", "key_total_template", "n_issues_template", "n_issues_llm", "tool_calls_template", "tool_calls_llm", "seconds_llm"]], "06_agent_case_by_case.csv")
        S = R("06_agent_comparison.csv")
        f, ax = plt.subplots(figsize=(8, 4)); K = [("fact_accuracy", "事实正确率"), ("valid_citation_rate", "有效引用率"), ("key_evidence_coverage", "关键证据覆盖"), ("unsupported_statement_rate", "无依据陈述率\n（越低越好）")]
        for i, (_, r) in enumerate(S.iterrows()):
            v = [r[k] * 100 for k, _ in K]; x = np.arange(4) + (i - .5) * .36
            ax.bar(x, v, .34, color=C[i], label="规则模板" if r["mode"] == "template" else f"本地大模型 {r['model']}")
            for u, w in zip(x, v): ax.text(u, w + 1.5, f"{w:.0f}", ha="center", fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in K]); ax.set_ylim(0, 118); ax.set_ylabel("%"); ax.set_title(f"同一批 {int(S.cases.iloc[0])} 个冻结案件：模板与大模型"); ax.legend(loc="upper center", ncols=2); sv(f, "fig6_agent.png")
    print("图已生成", FIG)


if __name__ == "__main__":
    main()
