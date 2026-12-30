# -*- coding: utf-8 -*-
"""第二轮（看过第 4 步测试结果后追加，单独标注）：曝光排序模型用在召回候选上变差，怀疑是样本选择偏差。
改法：直接用召回候选当训练样本。训练 = 第 10–17 天每天零点生成的候选，标签 = 当天是否正反馈（没曝光也算 0，是有噪声的标签）；
早停与选择 = 第 18–20 天；测试 = 第 21–30 天，候选与第 4 步完全相同。"""
import numpy as np, pandas as pd, lightgbm as lgb
from common import Ctx, Step, parse
from s01_data import load
from features import BASE, Store
import recall as rc
from metrics import paired_boot
from s04_rerank import evaluate

RT = ["热门", "ItemCF", "作者"]


def cand_feats(ST, cand, fs, L, d):
    """候选特征 = 第 d 天零点的历史快照 + 各路召回名次 + 融合分。L[r] 为 [用户, 100]。"""
    q, k = np.nonzero(cand >= 0); v = cand[q, k]; X = ST.base(q, v, np.full(len(q), d)); rk = []
    for r in RT: e = cand[:, :, None] == L[r][:, None, :]; h = e.any(2); rk.append(np.where(h, e.argmax(2) + 1, 999)[q, k])
    return q, k, v, np.column_stack([X, *rk, fs[q, k]]).astype(np.float32)


def main(ctx):
    cfg = ctx.cfg; S, R, V, nu = load(ctx); users = np.arange(nu); p = ctx.load("02_chosen.json"); ST = Store(S["u"], S["v"], S["day"], S["y"], V, nu); vd = cfg["recall"]["tune_days"]; fit = list(range(vd[0] - 8, vd[0])); w = {k: p["weights"][k] for k in RT}; NM = BASE + [f"{r}名次" for r in RT] + ["融合分"]
    feats = lambda cand, fs, L, d: cand_feats(ST, cand, fs, L, d)
    def gen(d):
        H = rc.Hist(S, V, nu, d); L = {"热门": rc.popular(H, users, 200, p["pop_window"])[0], "ItemCF": rc.itemcf(H, users, 200, p["cf_alpha"], p["cf_half_life"], cfg["recall"]["cf_hist_len"], p["cf_min_pos"])[0], "作者": rc.author_route(H, users, 200, p["author_half_life"])[0]}; c, f = rc.fuse(L, w, 100); return c, f, {r: L[r][:, :100] for r in RT}, rc.Targets(S, H, d, users)
    def pack(days):
        X, Y, G, keep = [], [], [], {}
        for d in days:
            c, f, L, T = gen(d); q, k, v, x = feats(c, f, L, d); y = np.isin(q.astype(np.int64) * T.nv + v, T.keys); g = np.bincount(q, minlength=nu); pos = np.bincount(q, weights=y, minlength=nu) > 0; m = pos[q]; X.append(x[m]); Y.append(y[m]); G.append(g[pos]); keep[d] = (c, f, L, T)
        return np.vstack(X), np.concatenate(Y).astype(int), np.concatenate(G), keep
    Xa, Ya, Ga, _ = pack(fit); Xb, Yb, Gb, KV = pack(vd); print("  候选训练行", len(Ya), "正例率", Ya.mean().round(4), flush=True); iv = [NM.index("tag")]
    a = lgb.Dataset(Xa, Ya, group=Ga, feature_name=[f"f{i}" for i in range(len(NM))], categorical_feature=iv); b = lgb.Dataset(Xb, Yb, group=Gb, reference=a)
    m = lgb.train({"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "num_leaves": 31, "learning_rate": .05, "min_data_in_leaf": 200, "feature_fraction": .8, "lambda_l2": 10., "verbose": -1, "seed": cfg["seed"], "deterministic": True}, a, 500, [b], callbacks=[lgb.early_stopping(40, verbose=False)]); print("  轮数", m.best_iteration, flush=True)
    ctx.csv("04b_importance.csv", sorted([{"特征": n, "增益": float(g)} for n, g in zip(NM, m.feature_importance("gain"))], key=lambda r: -r["增益"])); m.save_model(str(ctx.cache / "ranker_candidate.txt"))
    def ev(days, get):
        A = {}
        for d in days:
            c, f, L, T = get(d); q, k, v, x = feats(c, f, L, d); s = np.full(c.shape, -np.inf); s[q, k] = m.predict(x)
            for nm, sc, how in (("召回原序", f.astype(float), ("无", 0)), ("候选训练的重排模型", s, ("无", 0)), ("候选训练的重排模型+作者上限1", s, ("作者上限", 1))): A.setdefault(nm, []).append(evaluate(c, sc, T, users, V, how, 10).assign(day=d))
        return {k: pd.concat(v, ignore_index=True) for k, v in A.items()}
    def gt(d): z = np.load(ctx.cache / f"cand_{d}.npz"); return z["cand"], z["score"], {r: z[f"r_{r}"] for r in RT}, rc.Targets(S, rc.Hist(S, V, nu, d), d, users)
    # 控制变量：把“训练样本”“损失函数”“召回名次特征”三处改动拆开
    nb = len(BASE); g2 = dict(num_leaves=31, learning_rate=.05, min_data_in_leaf=200, feature_fraction=.8, lambda_l2=10., verbose=-1, seed=cfg["seed"], deterministic=True); mk = lambda n, lab: (lgb.Dataset(Xa[:, :n], Ya, group=Ga, categorical_feature=iv), lgb.Dataset(Xb[:, :n], Yb, group=Gb, categorical_feature=iv)); alt = {}
    for nm, n, ob in (("只换样本：基础特征+二分类", nb, "binary"), ("换样本+排序损失", nb, "lambdarank"), ("换样本+召回名次特征(二分类)", len(NM), "binary")): d1, d2 = mk(n, ob); alt[nm] = (n, lgb.train({**g2, "objective": ob, "metric": "ndcg", "eval_at": [10]}, d1, 500, [d2], callbacks=[lgb.early_stopping(40, verbose=False)]))
    ab = {}
    for d in range(cfg["test_days"][0], cfg["test_days"][1] + 1):
        c, f, L, T = gt(d); q, k, v, x = feats(c, f, L, d)
        for nm, (n, mm) in {**alt, "三处都改(最终)": (len(NM), m)}.items(): sc = np.full(c.shape, -np.inf); sc[q, k] = mm.predict(x[:, :n]); ab.setdefault(nm, []).append(evaluate(c, sc, T, users, V, ("无", 0), 10))
    e0 = pd.read_csv(ctx.res / "04_test_all.csv"); e0 = e0[(e0.排序 == "模型排序") & (e0.重排 == "无")].iloc[0]; print(ctx.csv("04b_ablation.csv", [{"方案": "曝光日志训练(基础特征+二分类)", "命中数": int(e0.命中数), "NDCG@10": e0["NDCG@10"]}] + [{"方案": k, "命中数": int(pd.concat(v).命中.sum()), "NDCG@10": pd.concat(v)["NDCG@10"].mean()} for k, v in ab.items()]).round(4).to_string(), flush=True)
    col = ["Recall@10", "NDCG@10", "条件Recall@10", "条件NDCG@10", "作者数", "标签数", "列表内相似度"]; rows, bt = [], []
    for nm, X in (("验证", ev(vd, lambda d: KV[d])), ("测试", ev(range(cfg["test_days"][0], cfg["test_days"][1] + 1), gt))):
        for k, x in X.items(): rows.append({"阶段": nm, "方案": k, "命中数": int(x.命中.sum()), **x[col].mean().to_dict()})
        if nm == "测试":
            X["候选训练的重排模型+作者上限1"].to_csv(ctx.cache / "final_user_day_b.csv", index=False)
            for k in list(X)[1:]:
                for c in ("Recall@10", "NDCG@10", "作者数"): e = (X[k][c] - X["召回原序"][c]).groupby(X[k].u).mean().to_numpy(); q, lo, hi = paired_boot(e, None, cfg["bootstrap"]); bt.append({"方案": k, "对照": "召回原序", "指标": c, "差": q, "95%下": lo, "95%上": hi})
    print(ctx.csv("04b_result.csv", rows).round(4).to_string()); print(ctx.csv("04b_bootstrap.csv", bt).round(5).to_string())


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "04b 候选样本重排"): main(ctx)
