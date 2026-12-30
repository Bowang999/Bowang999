# -*- coding: utf-8 -*-
"""第 4 步：召回候选 → 可部署排序 → 重排，端到端评估。方案在验证期选定后才看测试期。"""
import numpy as np, pandas as pd, lightgbm as lgb, torch
from common import Ctx, Step, parse
from s01_data import load
from features import Store, user_day_seq
import recall as rc, tower as tw, rerank as rr
from metrics import ndcg_at_k, paired_boot
from s02_recall import ROUTES, day_lists


def lists_for(cand, fs, model, ST, d, V, rk):
    """cand [用户,100]；fs 融合分。返回各排序方案的分数。"""
    q, k = np.nonzero(cand >= 0); v = cand[q, k]; s = np.full(cand.shape, -np.inf); s[q, k] = model.predict(ST.base(q, v, np.full(len(q), d))) if len(q) else 0
    r1 = np.argsort(np.argsort(-fs, 1, kind="stable"), 1); r2 = np.argsort(np.argsort(-s, 1, kind="stable"), 1)
    out = {"召回原序": fs.astype(float), "模型排序": s}
    for w in (0.25, 0.5, 0.75): b = (1 - w) / (20 + r1) + w / (20 + r2); b[cand < 0] = -np.inf; out[f"混合排序(模型权重{w})"] = b
    return out


def evaluate(cand, sc, tgt, users, V, how, n):
    A, T = V["author"], V["tag"]; keys = tgt.keys; st = np.searchsorted(keys, users.astype(np.int64) * tgt.nv); en = np.searchsorted(keys, (users.astype(np.int64) + 1) * tgt.nv); rows = []
    for i in range(len(users)):
        m = cand[i] >= 0; ids, s = cand[i][m], sc[i][m]
        if how[0] == "无": L = ids[np.argsort(-s, kind="stable")][:n]
        elif how[0] == "作者上限": L, _ = rr.author_cap(ids, s, A, n, how[1])
        else: L = rr.mmr(ids, s, A, T, n, how[1])
        t = keys[st[i]:en[i]] % tgt.nv; inc = np.intersect1d(t, ids); h = int(np.isin(L, t).sum())
        rows.append({"u": users[i], "目标": len(t), "候选内目标": len(inc), "命中": h, "Recall@10": h / len(t) if len(t) else np.nan, "NDCG@10": ndcg_at_k(L, t, n),
                     "条件Recall@10": h / min(len(inc), n) if len(inc) else np.nan, "条件NDCG@10": ndcg_at_k(L, inc, n) if len(inc) else np.nan, **rr.diversity(np.asarray(L), A, T)})
    return pd.DataFrame(rows)


def main(ctx):
    cfg = ctx.cfg; c = cfg["rerank"]; S, R, V, nu = load(ctx); users = np.arange(nu); p = ctx.load("02_chosen.json"); model = lgb.Booster(model_file=str(ctx.cache / "ranker_deploy.txt")); ST = Store(S["u"], S["v"], S["day"], S["y"], V, nu)
    voc = tw.Vocab(S["v"][S["day"] <= cfg["train_days"][1]], V, cfg["tower"]["min_video_freq"], cfg["tower"]["min_author_freq"]); net = tw.Tower(voc.n, nu, cfg["tower"]["dim"]); net.load_state_dict(torch.load(ctx.cache / "tower_0.pt")); net.eval()
    vd = cfg["recall"]["tune_days"]; seq = dict(zip(vd, user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, vd, cfg["tower"]["hist_len"]))); n = c["topn"]
    hows = [("无", 0)] + [("作者上限", k) for k in c["author_cap"]] + [("MMR", l) for l in c["mmr_lambda"] if l < 1]
    def run(days, getter, sorts, hs):
        acc = {}
        for d in days:
            cand, fs, T = getter(d); X = lists_for(cand, fs, model, ST, d, V, None)
            for s in sorts:
                for h in hs: acc.setdefault((s, h), []).append(evaluate(cand, X[s], T, users, V, h, n).assign(day=d))
        return {k: pd.concat(v, ignore_index=True) for k, v in acc.items()}
    def gv(d):
        H = rc.Hist(S, V, nu, d); L = day_lists(H, users, S, cfg, p, {"双塔": net}, voc, 200, seq[d]); return *rc.fuse({k: L[k] for k in ROUTES}, p["weights"], 100), rc.Targets(S, H, d, users)
    def gt(d):
        z = np.load(ctx.cache / f"cand_{d}.npz"); return z["cand"], z["score"], rc.Targets(S, rc.Hist(S, V, nu, d), d, users)
    col = ["Recall@10", "NDCG@10", "条件Recall@10", "条件NDCG@10", "作者数", "作者重复率", "标签数", "列表内相似度"]; allsorts = ["召回原序", "模型排序"] + [f"混合排序(模型权重{w})" for w in (0.25, 0.5, 0.75)]
    fmt = lambda acc: pd.DataFrame([{"排序": s, "重排": f"{h[0]}{h[1] if h[1] else ''}", "用户日": int((x.目标 > 0).sum()), "命中数": int(x.命中.sum()), **x[col].mean().to_dict()} for (s, h), x in acc.items()])
    a = run(vd, gv, allsorts, hows); tv = fmt(a); ctx.csv("04_valid_all.csv", tv)
    base = tv[tv.重排 == "无"].sort_values("NDCG@10", ascending=False).iloc[0]; best = base.排序
    ok = tv[(tv.排序 == best) & (tv.重排 != "无") & (tv["NDCG@10"] >= base["NDCG@10"] * (1 - c["max_ndcg_loss"]))]
    ch = ok.sort_values(["作者数", "NDCG@10"], ascending=False).iloc[0].重排 if len(ok) else "无"
    sel = {"排序": best, "重排": ch, "规则": f"验证期 NDCG@10 最高的排序；相关性相对损失≤{c['max_ndcg_loss']:.0%} 的重排里作者数最多者"}; ctx.save("04_chosen.json", sel); print(sel, flush=True)
    b = run(range(cfg["test_days"][0], cfg["test_days"][1] + 1), gt, allsorts, hows); tt = fmt(b); ctx.csv("04_test_all.csv", tt); print(tt[tt.重排 == "无"].round(4).to_string()); print(tt[tt.排序 == best].round(4).to_string())
    hk = {f"{h[0]}{h[1] if h[1] else ''}": h for h in hows}; g = lambda s, h: b[(s, hk[h])]; cmp = []
    for nm, x, y in [("模型排序 vs 召回原序", g("模型排序", "无"), g("召回原序", "无")), (f"{best} vs 召回原序", g(best, "无"), g("召回原序", "无")), (f"{best}+{ch} vs 不重排", g(best, ch), g(best, "无"))]:
        for m in ("Recall@10", "NDCG@10", "作者数"):
            e = (x[m] - y[m]).groupby(x.u).mean().to_numpy(); q, lo, hi = paired_boot(e, None, cfg["bootstrap"]); cmp.append({"比较": nm, "指标": m, "差": q, "95%下": lo, "95%上": hi, "用户数": int((~np.isnan(e)).sum())})
    ctx.csv("04_bootstrap.csv", cmp); print(pd.DataFrame(cmp).round(5).to_string())
    f = g(best, ch); hl = {d: np.bincount(S["u"][(S["day"] < d) & (S["y"] > 0)], minlength=nu) for d in f.day.unique()}; f = f.assign(历史=[hl[d][u] for d, u in zip(f.day, f.u)])
    f["组"] = np.select([f.历史 == 0, f.历史 < 50, f.历史 < 500], ["无历史", "1-49条", "50-499条"], "500条以上"); ctx.csv("04_by_history.csv", f.groupby("组").agg(用户日=("u", "size"), **{x: (x, "mean") for x in ("目标", "候选内目标", "Recall@10", "NDCG@10", "作者数")}).reset_index())
    f.to_csv(ctx.cache / "final_user_day.csv", index=False)


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "04 端到端与重排"): main(ctx)
