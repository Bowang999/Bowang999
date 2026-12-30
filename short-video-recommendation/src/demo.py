# -*- coding: utf-8 -*-
"""演示：输入匿名用户编号和历史截止日，输出每条推荐的召回来源、排序前后名次、去重原因。
用法  python src/demo.py --user 12 --day 25 ；--user new 演示没有历史的新用户；--case fail 找一个零命中案例。"""
import argparse
import numpy as np, pandas as pd, lightgbm as lgb
from common import Ctx
from s01_data import load
from features import Store
import recall as rc, rerank as rr
from s04b_candidate_ranker import RT, cand_feats


def diagnose(t, H, cand, rk, L):
    """零命中定位：目标在候选池 / 召回 / 排序 / 重排哪一步丢的。"""
    r = {"目标数": len(t), "①不在候选池(新视频)": int((H.exp[t] == 0).sum())}; inp = t[H.exp[t] > 0]; r["②在池内但没被召回"] = int((~np.isin(inp, cand)).sum()); got = inp[np.isin(inp, cand)]
    r["③召回了但排序没进前10"] = int((~np.isin(got, rk[:10])).sum()); r["④进了前10又被重排挤掉"] = int((np.isin(got, rk[:10]) & ~np.isin(got, L)).sum()); r["命中"] = int(np.isin(t, L).sum()); return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/main.json"); ap.add_argument("--user", default="0"); ap.add_argument("--day", type=int, default=21); ap.add_argument("--case", default=""); ap.add_argument("--save", default=""); a = ap.parse_args()
    ctx = Ctx(a.config); S, R, V, nu = load(ctx); d = a.day; H = rc.Hist(S, V, nu, d)
    if a.case == "fail":
        f = pd.read_csv(ctx.cache / "final_user_day_b.csv"); f = f[(f.day == d) & (f.命中 == 0) & (f.目标 > 0)].sort_values("目标", ascending=False); u = int(f.u.iloc[0])
    else: u = 0 if a.user == "new" else int(a.user)
    if a.user == "new":
        c = rc.popular(H, np.array([nu + 5]), 100, ctx.load("02_chosen.json")["pop_window"])[0][0]; ids = c[c >= 0]; L, why = rr.author_cap(ids, -np.arange(len(ids), dtype=float), V["author"], 10, 1)
        out = pd.DataFrame({"名次": range(1, len(L) + 1), "视频": V["vid"][L], "来源": "热门(无历史回退)", "作者": V["author_id"][V["author"][L]]}); head = "新用户：没有历史，个性化各路为空，回退到热门榜并做作者去重。"; dg = None
    else:
        z = np.load(ctx.cache / f"cand_{d}.npz"); cand, fs = z["cand"][u:u + 1], z["score"][u:u + 1]; full = np.full((nu, 100), -1); full[u] = cand; fsf = np.full((nu, 100), -np.inf); fsf[u] = fs
        ST = Store(S["u"], S["v"], S["day"], S["y"], V, nu); m = cand[0] >= 0; full = np.full((nu, 100), -1); full[u] = cand; fsf = np.zeros((nu, 100), np.float32); fsf[u] = np.where(m, fs[0], 0)
        q, k, _v, x = cand_feats(ST, full, fsf, {r: z[f"r_{r}"] for r in RT}, d); sc = np.full(100, -np.inf); sc[k] = lgb.Booster(model_file=str(ctx.cache / "ranker_candidate.txt")).predict(x); ids = cand[0][m]; s = ps = sc[m]
        rk = ids[np.argsort(-s, kind="stable")]; L, why = rr.author_cap(ids, s, V["author"], 10, 1)
        t = rc.Targets(S, H, d, np.arange(nu)).keys; t = t[t // len(V["vid"]) == u] % len(V["vid"]); src = lambda v: "+".join(k[2:] for k in z.files if k.startswith("r_") and v in z[k][u])
        out = pd.DataFrame([{"最终名次": i + 1, "视频": V["vid"][v], "作者": V["author_id"][V["author"][v]], "召回来源": src(v), "召回名次": int(np.flatnonzero(ids == v)[0]) + 1, "排序名次": int(np.flatnonzero(rk == v)[0]) + 1, "模型分": round(float(ps[ids == v][0]), 4), "当天正反馈": int(v in t)} for i, v in enumerate(L)])
        head = f"用户 {u}，历史截至第 {d} 天零点，历史正反馈 {int((H.pu == u).sum())} 条，方案 候选训练的重排模型+同作者最多1条"; dg = diagnose(t, H, ids, rk, L)
        if why: head += "\n被去重：" + "；".join(f"视频{V['vid'][k]}（{w}）" for k, w in list(why.items())[:8])
    txt = head + "\n" + out.to_string(index=False) + ("\n目标去向：" + str(dg) if dg else ""); print(txt)
    if a.save: (ctx.res / a.save).write_text(txt, encoding="utf-8")


if __name__ == "__main__": main()
