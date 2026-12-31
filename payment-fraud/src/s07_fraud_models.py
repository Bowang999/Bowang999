# -*- coding: utf-8 -*-
"""第 7 步：同一时间窗口上的模型消融。可断点续跑：每个模型的预测与训练状态缓存在 cache/。

候选（跑之前定下）：
  L0 原始字段 LightGBM；L0k 只留含义明确的字段；L1 严格历史 LightGBM（主基准）；L1a 去掉日期锚点；L1w 加权损失；Lold 旧版特征定义在新切分上重训
  MLP 无序列对照；GRU（K=5/10/20，在验证期选 K）；Transformer（用选中的 K）；IF Isolation Forest（无监督对照）
早停、选 K 只用验证期 AP；融合权重在验证期拟合，是否采用看校准期；测试期只在最后汇总时使用。
用法：python s07_fraud_models.py [--budget 秒]   返回码 3 表示时间用完，重跑即续。
"""
import argparse
import math
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP

from config import set_seed
from fraud_lib import *

T0 = time.time()
SEED = CFG["seed"]


def prepare():
    f = CACHE / "features.parquet"
    df = load_raw()
    seg = split_time(df.TransactionDT)
    if not f.exists():
        uid, dev = make_keys(df)
        H, U = hist_features(df, uid, dev)
        enc = Encoder().fit(df[seg == 0])
        json.dump(enc.maps, open(CACHE / "encoder.json", "w", encoding="utf-8"), ensure_ascii=False)
        X = pd.concat([df[RAW_NUM].astype("float32"), row_features(df), enc.transform(df), H], axis=1)
        X.to_parquet(f, index=False)
        np.save(CACHE / "seq.npy", U.seq(max(CFG["seq_lengths"])))
    return df, seg, pd.read_parquet(f), np.load(CACHE / "seq.npy")


def history_profile(df, seg, X, dev_known):
    rows = []
    for i, s in enumerate(SEG):
        n = X.u_n[seg == i]
        k = X.u_known[seg == i]
        rows.append(dict(segment=s, rows=len(n), no_uid=float((k == 0).mean()), new_uid=float(((k == 1) & (n == 0)).mean()), hist_1_4=float(((n >= 1) & (n < 5)).mean()), hist_5_9=float(((n >= 5) & (n < 10)).mean()), hist_10_19=float(((n >= 10) & (n < 20)).mean()), hist_20plus=float((n >= 20).mean()), device_known=float(dev_known[seg == i].mean())))
    print(save_csv(pd.DataFrame(rows), "07_history_profile.csv").round(4).to_string(), flush=True)


# ------------------------------------------------------------------ LightGBM
def lgbm(name, X, cols, cats, y, seg, spw=1.0):
    import logging
    import lightgbm as lgb
    q_ = logging.getLogger("lgb"); q_.setLevel(logging.ERROR); lgb.register_logger(q_)
    f = CACHE / f"pred_{name}.npy"
    if f.exists():
        return
    t = time.time()
    P = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=127, min_child_samples=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=1.0, max_cat_to_onehot=4, cat_smooth=50, seed=SEED, deterministic=True, force_row_wise=True, verbose=-1, num_threads=4, scale_pos_weight=spw)
    tr, va = seg == 0, seg == 1
    c = [x for x in cats if x in cols]
    a = lgb.Dataset(X.loc[tr, cols], y[tr], categorical_feature=c, free_raw_data=True)
    b = lgb.Dataset(X.loc[va, cols], y[va], reference=a)
    m = lgb.train(P, a, 3000 if not SMOKE else 100, valid_sets=[b], callbacks=[lgb.early_stopping(150, verbose=False)])
    p = np.full(len(y), np.nan, "float32")
    p[seg > 0] = m.predict(X.loc[seg > 0, cols], num_iteration=m.best_iteration)
    np.save(f, p)
    save_booster(m, CACHE / f"model_{name}.txt", m.best_iteration)
    json.dump(dict(name=name, features=len(cols), cols=cols, best_iter=m.best_iteration, scale_pos_weight=spw, seconds=round(time.time() - t, 1)), open(CACHE / f"meta_{name}.json", "w"))
    print(f"[{name}] 特征 {len(cols)} 轮数 {m.best_iteration} 验证 AP {AP(y[va], p[va]):.4f} 用时 {time.time()-t:.0f}s", flush=True)


# ------------------------------------------------------------------ 神经网络
def nets():
    import torch
    from torch import nn

    class Net(nn.Module):
        """当前交易：数值 + 缺失标记 + 类别嵌入 -> 128 维；历史：最近 K 笔 -> 64 维；拼接后分类。kind = mlp / gru / tfm"""

        def __init__(s, n_num, cards, kind, K, n_ev=9, d=64):
            super().__init__()
            s.kind, s.K = kind, K
            s.emb = nn.ModuleList([nn.Embedding(c, min(16, 2 + int(c ** .5))) for c in cards])
            e = sum(x.embedding_dim for x in s.emb)
            s.cur = nn.Sequential(nn.Linear(n_num + e, 256), nn.ReLU(), nn.Dropout(.2), nn.Linear(256, 128), nn.ReLU())
            h = 0
            if kind != "mlp":
                s.pe, s.ee = nn.Embedding(cards[0], 4), nn.Embedding(cards[3], 8)
                s.inp = nn.Linear(n_ev + 12, d)
                h = d
                if kind == "gru":
                    s.rnn = nn.GRU(d, d, batch_first=True)
                else:
                    s.pos = nn.Parameter(torch.randn(K + 1, d) * .02)
                    s.cls = nn.Linear(128, d)
                    s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, .1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
            s.out = nn.Sequential(nn.Dropout(.2), nn.Linear(128 + h, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(s, num, cat, ev, evc, mask):          # mask: True = 真实事件
            c = s.cur(torch.cat([num] + [m(cat[:, i]) for i, m in enumerate(s.emb)], 1))
            if s.kind == "mlp":
                return s.out(c).squeeze(1)
            x = torch.relu(s.inp(torch.cat([ev, s.pe(evc[:, :, 0]), s.ee(evc[:, :, 1])], 2)))
            if s.kind == "gru":                            # 序列左侧补位；补位步输入清零，没有历史时输出再乘 0
                x = x * mask.unsqueeze(2)
                h = s.rnn(x)[0][:, -1] * mask.any(1, keepdim=True)
            else:                                          # 当前交易做查询位，因此没有历史也不会出现全遮罩
                x = torch.cat([x, s.cls(c).unsqueeze(1)], 1) + s.pos
                pad = torch.cat([~mask, torch.zeros(len(x), 1, dtype=torch.bool, device=x.device)], 1)
                h = s.enc(x, src_key_padding_mask=pad)[:, -1]
            return s.out(torch.cat([c, h], 1)).squeeze(1)
    return torch, Net


class NNData:
    def __init__(s, df, X, seq, y, seg):
        import torch
        tr = seg == 0
        num = [c for c in RAW_NUM + ROW_NUM + HIST if c != "TransactionAmt"]   # 日期锚点随时间单调外推，不进神经网络
        N = X[num].to_numpy("float32", copy=True)
        miss = np.isnan(N)
        keep = miss[tr].mean(0) > .001
        N = np.sign(N) * np.log1p(np.abs(N))
        mu, sd = np.nanmean(N[tr], 0), np.nanstd(N[tr], 0) + 1e-6
        N = np.clip((N - mu) / sd, -5, 5)
        N[miss] = 0
        s.num = torch.from_numpy(np.concatenate([N, miss[:, keep].astype("float32")], 1))
        s.cat = torch.from_numpy(X[CAT].to_numpy("int64") + 1)               # -1 缺失 -> 0，0 未知 -> 1
        s.cards = [int(s.cat[tr, i].max()) + 1 if True else 0 for i in range(len(CAT))]
        s.cards = [max(c, 2) for c in s.cards]
        s.cat = torch.minimum(s.cat, torch.tensor(s.cards) - 1)
        s.t = torch.from_numpy(df.TransactionDT.to_numpy("float32", copy=True))
        z = lambda c: (np.log1p(df[c].fillna(0).to_numpy(float)) / 3).astype("float32")
        h = df.TransactionDT.to_numpy(float) / 86400 * 2 * np.pi
        s.ev = torch.from_numpy(np.stack([z("TransactionAmt"), z("C1"), z("C13"), np.sin(h).astype("float32"), np.cos(h).astype("float32")], 1))
        _, dev = make_keys(df)
        s.dev = torch.from_numpy(pd.factorize(dev)[0].astype("int64"))
        s.seq = torch.from_numpy(seq.astype("int64"))
        s.y = torch.from_numpy(np.asarray(y, "float32"))

    def batch(s, i, K):
        import torch
        num, cat = s.num[i], s.cat[i]
        if K == 0:
            return num, cat, None, None, None
        j = s.seq[i][:, -K:]
        m = j >= 0
        q = j.clamp(min=0)
        gap = torch.log1p((s.t[i][:, None] - s.t[q]).clamp(min=0)) / 15
        pc, ec, dv = s.cat[q, 0], s.cat[q, 3], s.dev[q]
        ev = torch.cat([s.ev[q], gap[..., None], (pc == cat[:, None, 0]).float()[..., None], (ec == cat[:, None, 3]).float()[..., None],
                        ((dv == s.dev[i][:, None]) & (dv >= 0)).float()[..., None]], 2)
        return num, cat, ev * m[..., None], torch.stack([pc, ec], 2) * m[..., None], m


def train_nn(name, D, kind, K, y, seg, budget, epochs=10, patience=2):
    torch, Net = nets()
    f, ck = CACHE / f"pred_{name}.npy", CACHE / f"ck_{name}.pt"
    if f.exists():
        return True
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    net = Net(D.num.shape[1], D.cards, kind, K)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    st = dict(ep=0, best=-1, bad=0, sec=0.0, log=[])
    if ck.exists():
        z = torch.load(ck, weights_only=False)
        net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); st = z["st"]
    tr, va = torch.from_numpy(np.flatnonzero(seg == 0)), torch.from_numpy(np.flatnonzero(seg == 1))
    lossf = torch.nn.BCEWithLogitsLoss()

    def pred(ix):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(*D.batch(b, K)) for b in ix.split(8192)]).numpy()
    longest = 0
    while st["ep"] < (epochs if not SMOKE else 2) and st["bad"] < patience:
        if time.time() - T0 + longest * 1.2 > budget:
            print("PAUSE", name, "epoch", st["ep"]); return False
        t = time.time()
        net.train()
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.5 ** (st["ep"] // 3))
        perm = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(SEED * 100 + st["ep"]))]
        for b in perm.split(1024):
            opt.zero_grad()
            l = lossf(net(*D.batch(b, K)), D.y[b])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        a = float(AP(y[seg == 1], pred(va)))
        st["ep"] += 1
        longest = time.time() - t
        st["sec"] += longest
        st["log"].append(a)
        if a > st["best"]:
            st["best"], st["bad"] = a, 0
            torch.save(net.state_dict(), CACHE / f"model_{name}.pt")
        else:
            st["bad"] += 1
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), st=st), ck)
        print(f"[{name}] epoch {st['ep']} 验证 AP {a:.4f} {longest:.0f}s", flush=True)
    net.load_state_dict(torch.load(CACHE / f"model_{name}.pt", weights_only=True))
    p = np.full(len(y), np.nan, "float32")
    ix = np.flatnonzero(seg > 0)
    p[ix] = 1 / (1 + np.exp(-pred(torch.from_numpy(ix))))
    np.save(f, p)
    json.dump(dict(name=name, kind=kind, K=K, params=int(sum(q.numel() for q in net.parameters())), epochs=st["ep"], valid_ap_by_epoch=st["log"], seconds=round(st["sec"], 1)), open(CACHE / f"meta_{name}.json", "w"))
    return True


def lz(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def summarise(df, seg, X, y, best_k):
    from sklearn.linear_model import LogisticRegression
    amt, day = df.TransactionAmt.to_numpy(float), np.floor(df.TransactionDT.to_numpy() / 86400)
    P = {f.stem[5:]: np.load(f) for f in sorted(CACHE.glob("pred_*.npy")) if not f.stem.startswith("pred_FUSE")}
    va, ca, te = seg == 1, seg == 2, seg == 3
    fus = {}
    for nme, parts in (("FUSE_L1+GRU", ["L1", f"GRU{best_k}"]), ("FUSE_L1+MLP", ["L1", "MLP"]), ("FUSE_L1+GRU+TFM", ["L1", f"GRU{best_k}", f"TFM{best_k}"])):
        m = LogisticRegression(C=1e4, max_iter=500).fit(np.c_[tuple(lz(P[q][va]) for q in parts)], y[va])
        p = np.full(len(y), np.nan)
        i = seg > 0
        p[i] = m.predict_proba(np.c_[tuple(lz(P[q][i]) for q in parts)])[:, 1]
        P[nme] = p
        np.save(CACHE / f"pred_{nme}.npy", p.astype("float32"))
        fus[nme] = dict(parts=parts, coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))
    json.dump(fus, open(OUT / "07_fusion.json", "w"), indent=1)
    rows = []
    for nme, p in P.items():
        for sn, m in (("valid", va), ("calib", ca), ("test", te)):
            rows.append(dict(model=nme, segment=sn, **report(y[m], p[m], amt[m])))
    R = save_csv(pd.DataFrame(rows), "07_ablation.csv")
    pd.set_option("display.width", 250)
    print(R[R.segment == "test"].sort_values("ap", ascending=False)[["model", "ap", "auc", "ks", "p@1%", "r@1%", "p@2%", "r@2%", "p@5%", "r@5%", "amt_r@1%", "amt_r@5%"]].round(4).to_string())
    # 是否采用融合：看校准期按天配对比较，区间下限 > 0 才采用
    from joblib import Parallel, delayed
    pairs = [(n, "L1") for n in P if n != "L1"] + [(n, "MLP") for n in P if n.startswith(("GRU", "TFM"))]
    nb = 300 if not SMOKE else 20
    b = Parallel(n_jobs=4)(delayed(lambda n, r, sn, yy, u, v, d: dict(model=n, reference=r, segment=sn, **day_bootstrap(yy, u, v, d, nb)))(n, r, sn, y[m], P[n][m], P[r][m], day[m]) for n, r in pairs for sn, m in (("calib", ca), ("test", te)))
    B = save_csv(pd.DataFrame(b), "07_vs_L1_day_bootstrap.csv")
    print(B.round(4).to_string())
    c = B[(B.segment == "calib") & (B.reference == "L1") & B.model.str.startswith("FUSE")].sort_values("delta_ap", ascending=False).iloc[0]
    ch = dict(best_seq_k=best_k, main=c.model if c.lo95 > 0 and not SMOKE else "L1", rule="融合只有在校准期按天配对自助的 95% 下限 > 0 时才采用，否则保留更简单的 L1", best_fusion=c.model, calib_delta_ap=float(c.delta_ap), calib_lo95=float(c.lo95))
    json.dump(ch, open(OUT / "07_chosen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(ch)
    # 分组：冷启动 / 历史长度 / uid 是否见过 / 设备是否已知
    n, kn = X.u_n.to_numpy(), X.u_known.to_numpy()
    uid, _ = make_keys(df)
    seen = uid.isin(set(uid[(seg < 3) & uid.notna()])).to_numpy()
    G = {"全部": te, "没有 uid": te & (kn == 0), "新 uid（无历史）": te & (kn == 1) & (n == 0), "历史 1-4 笔": te & (n >= 1) & (n < 5), "历史 5 笔以上": te & (n >= 5), "历史 20 笔以上": te & (n >= 20),
         "uid 在测试期前出现过": te & seen, "有 uid 但测试期才出现": te & (kn == 1) & ~seen, "有设备": te & (X.d_known.to_numpy() == 1), "无设备": te & (X.d_known.to_numpy() == 0)}
    rows = [dict(group=g, model=m_, n=int(m.sum()), fraud=int(y[m].sum()), fraud_rate=y[m].mean(), ap=AP(y[m], P[m_][m]), recall_at_5pct_global=float((P[m_][m & (y == 1)] >= np.quantile(P[m_][te], .95)).mean())) for g, m in G.items() if y[m].sum() > 5 for m_ in ("L0", "L1", "MLP", f"GRU{best_k}", f"TFM{best_k}", c.model)]
    S = save_csv(pd.DataFrame(rows), "07_groups.csv")
    print(S.pivot(index="group", columns="model", values="ap").join(S[S.model == "L1"].set_index("group")[["n", "fraud_rate"]]).round(4).to_string())
    w = np.floor(day / 7)
    save_csv(pd.DataFrame([dict(model=m_, week=int(k), n=int((te & (w == k)).sum()), fraud_rate=y[te & (w == k)].mean(), ap=AP(y[te & (w == k)], P[m_][te & (w == k)])) for m_ in ("L0", "L1", f"GRU{best_k}", c.model) for k in np.unique(w[te])]), "07_weekly.csv")
    M = [json.load(open(f)) for f in sorted(CACHE.glob("meta_*.json"))]
    save_csv(pd.DataFrame([{k: v for k, v in m.items() if k not in ("cols",)} for m in M]), "07_training_cost.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    set_seed(SEED)
    df, seg, X, seq = prepare()
    y = df.isFraud.to_numpy()
    if not (OUT / "07_history_profile.csv").exists():
        history_profile(df, seg, X, X.d_known.to_numpy())
    raw = RAW_NUM + ROW_NUM + CAT
    known = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"] + ROW_NUM + ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"]
    J = [("L0", raw, 1.), ("L1", raw + ANCHOR + HIST, 1.), ("L0k", known, 1.), ("L1a", raw + HIST, 1.), ("L1w", raw + ANCHOR + HIST, float(np.sqrt((y[seg == 0] == 0).sum() / y[seg == 0].sum())))]
    for n, cols, w in J:
        if not (CACHE / f"pred_{n}.npy").exists():
            if time.time() - T0 > a.budget * .55:
                print("PAUSE before", n); sys.exit(3)
            lgbm(n, X, cols, CAT, y, seg, w)
    if not (CACHE / "pred_Lold.npy").exists():
        if time.time() - T0 > a.budget * .3:
            print("PAUSE before Lold"); sys.exit(3)
        import s04_fraud_lgb as old
        d, r, b, g, c = old.build_features(df.drop(columns=["has_identity"]).copy())     # 旧定义：类别按全量编码、窗口含当前笔与并列
        assert (d.TransactionID.to_numpy() == df.TransactionID.to_numpy()).all()
        lgbm("Lold", d, r + b + g, c, y, seg)
        del d
    if not (CACHE / "pred_IF.npy").exists():
        from sklearn.ensemble import IsolationForest
        num = [c for c in RAW_NUM + ROW_NUM + HIST]
        N = X[num].to_numpy("float32", copy=True)
        med = np.nanmedian(N[seg == 0], 0)
        N = np.where(np.isnan(N), np.nan_to_num(med), N)
        m = IsolationForest(n_estimators=200, max_samples=4096, random_state=SEED, n_jobs=4).fit(N[seg == 0])
        p = np.full(len(y), np.nan, "float32")
        p[seg > 0] = -m.score_samples(N[seg > 0])
        np.save(CACHE / "pred_IF.npy", p)
        print("[IF] 完成", flush=True)
        del N
    D = NNData(df, X, seq, y, seg)
    for n, kind, K in [("MLP", "mlp", 0)] + [(f"GRU{k}", "gru", k) for k in CFG["seq_lengths"]]:
        if not train_nn(n, D, kind, K, y, seg, a.budget):
            sys.exit(3)
    best_k = max(CFG["seq_lengths"], key=lambda k: AP(y[seg == 1], np.load(CACHE / f"pred_GRU{k}.npy")[seg == 1]))
    if not train_nn(f"TFM{best_k}", D, "tfm", best_k, y, seg, a.budget):
        sys.exit(3)
    if time.time() - T0 > a.budget * .5:
        print("PAUSE before summary"); sys.exit(3)
    summarise(df, seg, X, y, best_k)
    print("完成")


if __name__ == "__main__":
    main()
