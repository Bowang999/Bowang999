# -*- coding: utf-8 -*-
"""第 14 步（补充检验一）：欺诈答案晚 30 天才知道，效果差多少；其中多少是答案旧，多少只是数据少。规则见 docs/补充检验方案.md。"""
import logging
import time

from joblib import Parallel, delayed

from fraud_extra import *

DELAY = 30 * 86400
ARMS = ["原做法", "晚到30天", "同样多、不延迟"]


def arm_seg(t, lo, hi, test):
    """[lo, hi) 的交易按时间分成 6:1:1；边界落在并列时间戳中间时归到前一段。其余为 -1，测试期为 3。"""
    n, seg = hi - lo, np.full(len(t), -1, "int8")
    seg[lo:hi] = 0
    for f in (.75, .875):
        seg[lo:hi] += t[lo:hi] > t[lo + int(n * f) - 1]
    seg[test] = 3
    return seg


def train(tag, df, X, seg, y, seed):
    import lightgbm as lgb
    f = FX / f"{tag}_s{seed}.npy"
    if f.exists():
        return np.load(f).astype(float)
    q = logging.getLogger("lgb"); q.setLevel(logging.ERROR); lgb.register_logger(q)
    t0, cols = time.time(), RAW_NUM + ROW_NUM + CAT + ANCHOR + HIST
    Z = pd.concat([X.drop(columns=CAT), Encoder().fit(df[seg == 0]).transform(df)], axis=1)[cols]
    P = dict(objective="binary", metric="auc", learning_rate=.03, num_leaves=127, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., max_cat_to_onehot=4, cat_smooth=50, seed=seed, deterministic=True, force_row_wise=True, verbose=-1, num_threads=4)
    A = lgb.Dataset(Z[seg == 0], y[seg == 0], categorical_feature=CAT)
    B = lgb.Dataset(Z[seg == 1], y[seg == 1], reference=A)
    m = lgb.train(P, A, 3000 if not REH else 20, valid_sets=[B], callbacks=[lgb.early_stopping(150, verbose=False)])
    p = np.full(len(y), np.nan, "float32")
    p[seg > 0] = m.predict(Z[seg > 0], num_iteration=m.best_iteration)
    np.save(f, p)
    (FX / f"{tag}_s{seed}.json").write_text(json.dumps(dict(best_iter=m.best_iteration)))
    print(f"{tag} 种子 {seed}：{m.best_iteration} 轮，{time.time() - t0:.0f} 秒", flush=True)        # 不打印任何效果
    return p.astype(float)


def main():
    guard("14_")
    df, seg0, y, a, day = load()
    t = df.TransactionDT.to_numpy(np.int64)
    X = pd.read_parquet(CACHE / "features.parquet")
    test, n3 = seg0 == 3, int((seg0 < 3).sum())
    T0 = t[n3]
    M = int((t <= T0 - DELAY).sum())
    S = {"原做法": seg0, "晚到30天": arm_seg(t, 0, M, test), "同样多、不延迟": arm_seg(t, n3 - M, n3, test)}
    assert t[S["晚到30天"] >= 0][:M].max() + DELAY <= T0 and all((S[k] == 3).sum() == test.sum() for k in ARMS)
    # ---- 核对
    P0, R0 = base_check(seg0, y, a, day)
    if not REH:
        g = train("gate", df, X, seg0, y, 42)
        assert np.array_equal(g.astype("float32"), P0[42].astype("float32"), equal_nan=True), "重训种子 42 与已有分数不同，停止"
        print("核对：重训原做法种子 42，分数逐位相同", flush=True)
    P, R = {"原做法": P0}, {"原做法": R0}
    for k, tag in (("晚到30天", "delay30"), ("同样多、不延迟", "same_size")):
        P[k] = {s: train(tag, df, X, S[k], y, s) for s in SEEDS}
        R[k] = {s: policy(P[k][s], S[k], y, a, day) for s in SEEDS}
    # ---- 汇总
    sp = [dict(arm=k, segment=SEG[i], start_day=t[S[k] == i].min() / 86400, end_day=t[S[k] == i].max() / 86400, n=int((S[k] == i).sum()), fraud_rate=y[S[k] == i].mean()) for k in ARMS for i in range(4)]
    print(put(pd.DataFrame(sp), "14_splits.csv").round(4).to_string())
    yt, dt = y[test], day[test]
    rows = [dict(arm=k, seed=s, ap=average_precision_score(yt, P[k][s][test]), auc=roc_auc_score(yt, P[k][s][test]), calibration=R[k][s]["calibration"], cost_per_10k=R[k][s]["q_cost"]["cost_per_10k"], tier_cost_per_10k=R[k][s]["q_tier"]["cost_per_10k"],
                 saving_share=1 - R[k][s]["q_cost"]["cost_per_10k"] / R[k][s]["q_tier"]["cost_per_10k"], fraud_stopped=R[k][s]["q_cost"]["fraud_stopped"], false_block_rate=R[k][s]["q_cost"]["false_block_rate"]) for k in ARMS for s in SEEDS]
    G = put(pd.DataFrame(rows), "14_seeds.csv")
    m = G.groupby("arm", sort=False).agg(ap_mean=("ap", "mean"), ap_sd=("ap", "std"), cost_mean=("cost_per_10k", "mean"), cost_sd=("cost_per_10k", "std"), tier_cost_mean=("tier_cost_per_10k", "mean"), saving_min=("saving_share", "min"), saving_max=("saving_share", "max"), fraud_stopped=("fraud_stopped", "mean"), false_block_rate=("false_block_rate", "mean")).reset_index()
    U = np.unique(dt)
    ix, nd = [np.flatnonzero(dt == u) for u in U], np.array([(dt == u).sum() for u in U])
    J = np.random.default_rng(42).integers(0, len(U), (300, len(U)))

    def one(j):
        i = np.concatenate([ix[q] for q in j])
        return [np.mean([average_precision_score(yt[i], P[k][s][test][i]) for s in SEEDS]) for k in ARMS]
    BA = np.array(Parallel(n_jobs=4)(delayed(one)(j) for j in J))
    K = np.random.default_rng(42).integers(0, len(U), (2000, len(U)))
    dl = lambda k, w: np.array([np.mean([R[k][s][w] for s in SEEDS], 0)[i].sum() for i in ix])
    CB = {k: dl(k, "loss_cost")[K].sum(1) / nd[K].sum(1) * 1e4 for k in ARMS}
    TB = {k: dl(k, "loss_tier")[K].sum(1) / nd[K].sum(1) * 1e4 for k in ARMS}
    m["saving_vs_tier"] = [m.tier_cost_mean[i] - m.cost_mean[i] for i in range(3)]
    m["saving_lo95"], m["saving_hi95"] = ([np.quantile(TB[k] - CB[k], q) for k in ARMS] for q in (.025, .975))
    print(put(m, "14_summary.csv").round(4).to_string())
    c = []
    W = G.pivot(index="seed", columns="arm", values="ap"), G.pivot(index="seed", columns="arm", values="cost_per_10k")
    for lab, u, v in (("总影响：晚到30天 − 原做法", 1, 0), ("数据变少：同样多不延迟 − 原做法", 2, 0), ("答案变旧：晚到30天 − 同样多不延迟", 1, 2)):
        for met, w, d in (("AP", W[0], BA[:, u] - BA[:, v]), ("每万笔成本", W[1], CB[ARMS[u]] - CB[ARMS[v]])):
            e = (w[ARMS[u]] - w[ARMS[v]]).to_numpy()
            lo, hi = np.quantile(d, .025), np.quantile(d, .975)
            c.append(dict(comparison=lab, metric=met, delta=e.mean(), lo95=lo, hi95=hi, seed_min=e.min(), seed_max=e.max(), seeds_positive=int((e > 0).sum()), verdict=judge(lo, hi, e)))
    print(put(pd.DataFrame(c), "14_comparison.csv").round(4).to_string())


if __name__ == "__main__":
    main()
