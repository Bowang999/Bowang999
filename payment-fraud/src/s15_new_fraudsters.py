# -*- coding: utf-8 -*-
"""第 15 步（补充检验二）：遇到以前没有欺诈记录的用户，还抓不抓得住。不训练。规则见 docs/补充检验方案.md。"""
from fraud_extra import *

G3 = ["以前有欺诈记录", "以前没有", "认不出用户"]


def main():
    guard("15_")
    df, seg, y, a, day = load()
    P, R = base_check(seg, y, a, day)
    uid, _ = make_keys(df)
    K = KeyIndex(uid, df.TransactionDT.to_numpy(np.int64))
    prior = K.total(y.astype(float))                              # 同一 uid、时间严格更早的欺诈笔数
    te = seg == 3
    g = np.where(~K.valid, 2, np.where(prior > 0, 0, 1))[te]
    chk = pd.DataFrame({"u": uid[te], "g": g}).dropna().groupby("u").g.apply(lambda v: (np.diff(v.to_numpy()) <= 0).all()).all()
    assert chk, "分组有误：一个用户有了欺诈记录之后不能再变回没有"
    yt, at, dt = y[te], a[te], day[te]
    cost = Cost(CFG)
    caught = {s: np.where(R[s]["act"] == 2, 1., np.where(R[s]["act"] == 1, cost.se, 0.)) for s in SEEDS}
    fb = {s: np.where(R[s]["act"] == 2, 1., np.where(R[s]["act"] == 1, 1 - cost.sp, 0.)) for s in SEEDS}
    rows = []
    for s in SEEDS:
        p = P[s][te]
        for i, n in enumerate(G3 + ["全部"]):
            m = g == i if i < 3 else np.ones(len(g), bool)
            f, w = m & (yt == 1), m & (yt == 0)
            rows.append(dict(seed=s, group=n, n=int(m.sum()), fraud=int(f.sum()), share_of_fraud=f.sum() / yt.sum(), fraud_rate=yt[m].mean(), ap=average_precision_score(yt[m], p[m]), auc=roc_auc_score(yt[m], p[m]), caught=caught[s][f].mean(), caught_amount=(caught[s] * at)[f].sum() / at[f].sum(), false_block_rate=fb[s][w].mean()))
        assert abs(rows[-1]["caught"] - R[s]["q_cost"]["fraud_stopped"]) < 1e-9
    D = put(pd.DataFrame(rows), "15_seeds.csv")
    M = D.groupby("group", sort=False).agg(n=("n", "first"), fraud=("fraud", "first"), share_of_fraud=("share_of_fraud", "first"), fraud_rate=("fraud_rate", "first"), ap_mean=("ap", "mean"), ap_sd=("ap", "std"), auc_mean=("auc", "mean"), caught_mean=("caught", "mean"), caught_sd=("caught", "std"), caught_amount_mean=("caught_amount", "mean"), false_block_mean=("false_block_rate", "mean")).reset_index()
    U = np.unique(dt)
    z = np.mean([caught[s] for s in SEEDS], 0)
    num = np.array([[(z * yt)[(dt == u) & (g == i)].sum() for u in U] for i in range(3)])
    den = np.array([[yt[(dt == u) & (g == i)].sum() for u in U] for i in range(3)])
    J = np.random.default_rng(42).integers(0, len(U), (2000, len(U)))
    B = np.array([num[i][J].sum(1) / den[i][J].sum(1) for i in range(3)])
    M["caught_lo95"], M["caught_hi95"] = ([*(np.quantile(B[i], q) for i in range(3)), np.nan] for q in (.025, .975))
    print(put(M, "15_summary.csv").round(4).to_string())
    c, w = [], D.pivot(index="seed", columns="group", values="caught")
    for i in (1, 2):
        e = (w[G3[i]] - w[G3[0]]).to_numpy()
        lo, hi = np.quantile(B[i] - B[0], .025), np.quantile(B[i] - B[0], .975)
        c.append(dict(comparison=f"{G3[i]} − {G3[0]}", metric="拦住的欺诈比例（笔数）", delta=e.mean(), lo95=lo, hi95=hi, seed_min=e.min(), seed_max=e.max(), verdict=judge(lo, hi, e)))
    print(put(pd.DataFrame(c), "15_comparison.csv").round(4).to_string())


if __name__ == "__main__":
    main()
