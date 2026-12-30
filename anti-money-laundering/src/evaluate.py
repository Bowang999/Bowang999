# -*- coding: utf-8 -*-
"""汇总评估、冻结主模型与告警、抽取调查案件。
主模型规则（事先定）：按 B → C → D → 融合 由简到繁，更复杂的模型只有在验证日按付款账户整群自助的 AP 差 95% 下限 > 0 时才替换当前模型。"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP

from common import *
from features import load

LABEL = {"R0_rule": "规则：ACH 且首次向该账户付款", "A_LR": "A 逻辑回归，仅交易属性", "A_LGB": "A LightGBM，仅交易属性", "B_LGB": "B LightGBM + 账户历史", "C_LGB_72h": "C B + 资金网络（72 小时）", "C_LGB_0h": "C B + 资金网络（全部历史）", "M_mlp": "对照 神经网络 + 账户历史，无图", "D_sage": "D GraphSAGE + 账户历史", "D_sage_noB": "D GraphSAGE，不含账户历史", "D_gat": "D 图注意力 + 账户历史", "F_C+D": "融合 C + GraphSAGE"}


def lz(p):
    p = np.clip(p.astype(float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def boot(y, a, b, cl, n=200, seed=0, top=60000):
    """按付款账户整群做 Poisson 自助，重算加权 AP。
    为了速度，每个模型只保留分数最高的 top 行：更靠后的阳性精确率低于 1%，对 AP 的贡献可忽略；分母仍是全部阳性的权重。"""
    _, c = np.unique(cl, return_inverse=True)
    r, d, P = np.random.default_rng(seed), [], np.flatnonzero(y == 1)
    o = [np.argsort(-s_, kind="stable")[:top] for s_ in (a, b)]
    Y, CC, cp, m = [y[i].astype(float) for i in o], [c[i] for i in o], c[P], c.max() + 1
    for _ in range(n):
        w, v = r.poisson(1., m).astype(float), []
        for yy, cc in zip(Y, CC):
            ww = w[cc]
            v.append(float((np.cumsum(ww * yy) / np.maximum(np.cumsum(ww), 1e-9) * ww * yy).sum() / max(w[cp].sum(), 1e-9)))
        d.append(v[0] - v[1])
    return float(np.quantile(d, .025)), float(np.quantile(d, .975))


def pick_rows(file, idx):
    """只取少数几行，分批读取，不把整张特征表放进内存。"""
    import pyarrow.parquet as pq
    k, r, u = 0, [], np.unique(idx)
    for b in pq.ParquetFile(WORK / file).iter_batches(batch_size=250000):
        i = u[(u >= k) & (u < k + b.num_rows)]
        if len(i):
            r.append(b.take(__import__("pyarrow").array(i - k)).to_pandas().set_axis(i, axis=0))
        k += b.num_rows
    return pd.concat(r).loc[list(idx)]


def main():
    q = pd.read_parquet(WORK / "q.parquet")
    F = pd.read_parquet(WORK / "feat_AB.parquet", columns=["fmt", "pair_n", "s_new", "d_new", "s_out_n", "s_in_n", "d_out_n", "d_in_n"])
    ach = json.load(open(WORK / "codes.json"))["formats"].index("ACH")
    y, sp, day = q.y.to_numpy(), q.split.to_numpy(), q.day.to_numpy()
    P = {k: np.load(WORK / f"pred_{k}.npy") for k in LABEL if (WORK / f"pred_{k}.npy").exists()}
    P["R0_rule"] = ((F.fmt == ach).to_numpy() * 1.0 / (1 + F.pair_n.to_numpy())).astype("float32")
    va, te = sp == 2, sp == 3
    cw = json.load(open(WORK / "window.json"))["window"] if (WORK / "window.json").exists() else CFG["graph_windows_hours"][0]
    C = f"C_LGB_{cw}h"
    if "D_sage" in P:
        m = LogisticRegression(C=1e4, max_iter=500).fit(np.c_[lz(P[C][va]), lz(P["D_sage"][va])], y[va])
        f = np.full(len(q), np.nan, "float32")
        ev = va | te
        f[ev] = m.predict_proba(np.c_[lz(P[C][ev]), lz(P["D_sage"][ev])])[:, 1]
        P["F_C+D"] = f
        json.dump(dict(coef_C=float(m.coef_[0, 0]), coef_D=float(m.coef_[0, 1]), note="融合权重在验证日拟合，因此验证日上的融合指标偏乐观"), open(RES / "03_fusion.json", "w"), ensure_ascii=False)
    rows = [dict(model=k, label=LABEL[k], segment=s, **evaluate(y[m], p[m], day[m])) for k, p in P.items() for s, m in (("valid", va), ("test", te))]
    R = save_csv(pd.DataFrame(rows), "02_ablation.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(R[R.segment == "test"].drop(columns=["label", "segment", "n"]).round(4).to_string())
    save_csv(pd.concat([daily_topk(y[te], p[te], day[te], k).assign(model=n) for n, p in P.items() for k in CFG["daily_alerts"]]), "02_daily_topk.csv")
    # ---- 配对比较：测试日整群自助 + 分日、分 6 小时时段
    b = [(C, "B_LGB")] + [(x, z) for x, z in (("D_sage", "M_mlp"), ("D_gat", "M_mlp"), ("D_sage", "B_LGB"), ("D_sage", C), ("D_gat", "D_sage"), ("F_C+D", C), ("F_C+D", "B_LGB"), ("B_LGB", "A_LGB"), ("B_LGB", "R0_rule")) if x in P and z in P]
    blk = q.t.to_numpy() // 360
    from joblib import Parallel, delayed
    cl, J = q.src.to_numpy(), [(x, z, s, m) for x, z in b for s, m in (("valid", va), ("test", te))]
    CI = Parallel(n_jobs=4, backend="threading")(delayed(boot)(y[m], P[x][m], P[z][m], cl[m]) for x, z, s, m in J)
    rows = []
    for (x, z, s, m), (lo, hi) in zip(J, CI):
        if len(y[m]):
            u = [k for k in np.unique(blk[m]) if y[m & (blk == k)].sum() >= 10]
            w = [AP(y[m & (blk == k)], P[x][m & (blk == k)]) - AP(y[m & (blk == k)], P[z][m & (blk == k)]) for k in u]
            dd = [AP(y[m & (day == k)], P[x][m & (day == k)]) - AP(y[m & (day == k)], P[z][m & (day == k)]) for k in np.unique(day[m])]
            rows.append(dict(model=x, reference=z, segment=s, delta_ap=AP(y[m], P[x][m]) - AP(y[m], P[z][m]), lo95=lo, hi95=hi, days_better=int(np.sum(np.array(dd) > 0)), days=len(dd), blocks_better=int(np.sum(np.array(w) > 0)), blocks=len(u)))
    B = save_csv(pd.DataFrame(rows), "02_paired.csv")
    print(B.round(4).to_string())
    cur, why = "B_LGB", []
    for x in [C] + [k for k in ("D_sage", "D_gat", "F_C+D") if k in P]:
        lo, hi = boot(y[va], P[x][va], P[cur][va], q.src.to_numpy()[va])
        why.append(dict(candidate=x, current=cur, valid_delta_ap=AP(y[va], P[x][va]) - AP(y[va], P[cur][va]), lo95=lo, hi95=hi, replaced=lo > 0))
        cur = x if lo > 0 else cur
    save_csv(pd.DataFrame(why), "03_model_choice.csv")
    print(pd.DataFrame(why).round(4).to_string(), "\n主模型:", cur)
    # ---- 分组
    new = ((F.s_new == 1) | (F.d_new == 1)).to_numpy()
    hist = (F.s_out_n + F.s_in_n + F.d_out_n + F.d_in_n).to_numpy()
    cu = json.load(open(WORK / "codes.json"))["currencies"]
    G = {"全部": te, "至少一方是新账户": te & new, "双方都有历史": te & ~new, "双方历史合计 ≥50 笔": te & (hist >= 50), "ACH": te & (F.fmt == ach).to_numpy(), "非 ACH": te & (F.fmt != ach).to_numpy(), "收付币种不同": te & (q.cur_paid != q.cur_recv).to_numpy()}
    top = q[te & (y == 1)].cur_paid.value_counts().index[:4]
    G.update({f"付款币种 {cu[c]}": te & (q.cur_paid == c).to_numpy() for c in top})
    K = CFG["primary_k"]
    al = {n: np.zeros(len(q), bool) for n in P}
    for n, p in P.items():
        for d in np.unique(day[te]):
            i = np.flatnonzero(te & (day == d))
            al[n][i[np.argsort(-p[i], kind="stable")[:K]]] = True
    S = save_csv(pd.DataFrame([dict(group=g, model=n, n=int(m.sum()), positives=int(y[m].sum()), ap=AP(y[m], P[n][m]) if y[m].sum() else np.nan, recall_in_daily_alerts=float(al[n][m & (y == 1)].mean()) if y[m].sum() else np.nan) for g, m in G.items() for n in P if n not in ("A_LR",)]), "04_groups.csv")
    print(S.pivot(index="group", columns="model", values="ap").join(S[S.model == "B_LGB"].set_index("group")[["n", "positives"]]).round(3).to_string())
    # ---- 告警重叠与案例复盘
    pos = te & (y == 1)
    ov = [dict(a=x, b=z, both=int((al[x] & al[z] & pos).sum()), only_a=int((al[x] & ~al[z] & pos).sum()), only_b=int((~al[x] & al[z] & pos).sum()), neither=int((~al[x] & ~al[z] & pos).sum())) for x, z in ((C, "B_LGB"),) + ((("D_sage", "B_LGB"), ("D_sage", C)) if "D_sage" in P else ())]
    print(save_csv(pd.DataFrame(ov), "04_alert_overlap.csv").to_string())
    cs = []
    g = np.flatnonzero(al[C] & ~al["B_LGB"] & pos)
    if len(g):
        j = g[np.argmax(lz(P[C][g]) - lz(P["B_LGB"][g]))]; cs.append(("图信息带来增量：C 进入当日告警，B 没有", j))
    g = np.flatnonzero(al[cur] & te & (y == 0))
    if len(g):
        cs.append(("误报：主模型当日告警中分数最高的正常交易", g[np.argmax(P[cur][g])]))
    g = np.flatnonzero(pos & ~al[cur])
    if len(g):
        cs.append(("漏报：主模型分数最低的洗钱交易", g[np.argmin(P[cur][g])]))
    out, X = [], pick_rows(f"feat_C_{cw}h.parquet", [j for _, j in cs])
    for t_, j in cs:
        r = q.iloc[j]
        out.append(dict(case=t_, transaction_id=f"{NAME}-{int(r.row)}", day=int(r.day), amount=float(r.amt_paid), currency=cu[int(r.cur_paid)], ach=bool(F.fmt.iloc[j] == ach), pair_n=float(F.pair_n.iloc[j]), y=int(y[j]), **{f"score_{n}": float(P[n][j]) for n in P if n in ("B_LGB", C, "D_sage", "F_C+D")}, **{k: float(X.loc[j, k]) for k in ("ach_cycle3", "ach_cycle4", "ach_scatter_gather", "ach_comp_s", "ach_s_up2", "ach_d_down2")}))
    print(save_csv(pd.DataFrame(out), "04_case_review.csv").T.to_string())
    M = [json.load(open(f)) for f in sorted(WORK.glob("meta_*.json"))]
    save_csv(pd.DataFrame([{k: v for k, v in m.items() if k not in ("top_features", "valid_ap_by_epoch")} for m in M]), "02_cost.csv")
    top = json.load(open(WORK / f"meta_{C}.json"))["top_features"]
    save_csv(pd.DataFrame([dict(feature=k, gain_share=v) for k, v in top.items()]), "04_top_features_C.csv")
    json.dump(dict(main=cur, network_window_h=cw, primary_k=K), open(RES / "03_chosen.json", "w"))
    cases(q, P[cur], al[cur], new, y, cur, F, ["feat_AB.parquet", f"feat_C_{cw}h.parquet"] if cur.startswith(("B", "C")) else None, te)


def cases(q, p, alert, new, y, cur, F, X, te):
    """预先按分层随机抽案件：真标签只用来分层抽样，写在单独的评估文件里，不进入助手能读到的 05_cases.json。"""
    if (RES / "05_cases.json").exists():
        print("案件已冻结，沿用", RES / "05_cases.json"); return
    r, n = np.random.default_rng(CFG["seed"]), CFG["agent"]["n_alerts"]
    ins = (F.s_out_n + F.s_in_n == 0).to_numpy()
    pool = [("告警-正常样本", alert & (y == 0) & ~new), ("告警-异常样本", alert & (y == 1) & ~new), ("告警-涉及新账户", alert & new & ~ins), ("付款方无历史", te & ins & (p >= np.quantile(p[te], .99)))]
    used, C, L = set(), [], []
    for i, (nm, m) in enumerate(pool):
        z = np.array([k for k in np.flatnonzero(m) if k not in used])
        for k in r.choice(z, min(len(z), n // 4), replace=False):
            used.add(int(k))
            C.append((nm, int(k)))
    import lightgbm as lgb
    ex = {}
    if X is not None:
        b = lgb.Booster(model_file=str(WORK / f"model_{cur}.txt"))
        c = b.feature_name()
        ks = [k for _, k in C]
        V = pd.concat([pick_rows(f, ks) for f in X], axis=1)[c]
        W = b.predict(V, pred_contrib=True)[:, :-1]
        for a, (_, k) in enumerate(C):
            ex[k] = [dict(feature=c[j], value=None if np.isnan(V.iloc[a, j]) else round(float(V.iloc[a, j]), 4), contribution=round(float(W[a, j]), 4)) for j in np.argsort(-W[a])[:5]]
    J = [dict(row=int(q.row[k]), stratum="证据不足" if nm == "付款方无历史" else "新账户" if "新账户" in nm else "一般告警", insufficient=nm == "付款方无历史", explanation=dict(score=round(float(p[k]), 6), model=cur, note="分数只是风险提示", top_features=ex.get(k, []))) for nm, k in C]
    json.dump(J, open(RES / "05_cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_csv(pd.DataFrame([dict(transaction_id=f"{NAME}-{int(q.row[k])}", sampling_stratum=nm, label=int(y[k])) for nm, k in C]), "05_cases_labels_eval_only.csv")
    print("案件", len(C), pd.Series([a for a, _ in C]).value_counts().to_dict())


if __name__ == "__main__":
    main()
