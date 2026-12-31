# -*- coding: utf-8 -*-
"""第 12 步：给深度模型一次更公平的机会——显卡、小范围调参、多个随机种子。
规则（跑之前定下）：
  调参只看验证期 AP，种子固定 42；每类网络 4 组（宽度 64/128 × 学习率 1e-3/5e-4），GRU 另选序列长度 10/20，Transformer 固定 20。
  选定后换 5 个种子重新训练，报告测试期均值与标准差；LightGBM 主模型和原始字段模型同样换 5 个种子。
  按用户历史长短分组，核对历史特征的作用是不是每个种子都一致（12_history_groups.csv；看过第 7 步的分组结果后补做）。
  另报“5 个种子平均”的集成；融合是否采用仍按第 7 步的规则（校准期按天配对，下限 > 0）。
没有显卡也能跑，会慢很多。每个模型单独缓存，可以中断续跑。"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP

import fraud_lib as FL
from fraud_lib import *
from s07_fraud_models import NNData, lz, nets, prepare

SEEDS = [42, 43, 44, 45, 46] if not SMOKE else [42, 43]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
D12 = CACHE / "seeds"
D12.mkdir(exist_ok=True)


def fit(tag, D, kind, K, d, lr, seed, y, seg, epochs=15, patience=3, predict=True):
    """返回 (验证期最好 AP, 预测)。"""
    f, m = D12 / f"{tag}.npy", D12 / f"{tag}.json"
    if m.exists() and (f.exists() or not predict):
        return json.load(open(m))["valid_ap"], np.load(f) if predict else None
    t0 = time.time()
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    _, Net = nets()
    net = Net(D.num.shape[1], D.cards, kind, K, d=d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    tr, va = (torch.from_numpy(np.flatnonzero(seg == i)).to(DEV) for i in (0, 1))
    lossf = torch.nn.BCEWithLogitsLoss()

    def pred(ix):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(*D.batch(b, K)) for b in ix.split(16384)]).float().cpu().numpy()
    best, bad, state, log = -1, 0, None, []
    for ep in range(epochs if not SMOKE else 1):
        net.train()
        for g in opt.param_groups:
            g["lr"] = lr * .5 ** (ep // 4)
        perm = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed * 100 + ep)).to(DEV)]
        for b in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            lossf(net(*D.batch(b, K)), D.y[b]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        a = float(AP(y[seg == 1], pred(va)))
        log.append(round(a, 5))
        if a > best:
            best, bad, state = a, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    p = None
    if predict:
        net.load_state_dict(state)
        p = np.full(len(y), np.nan, "float32")
        ix = np.flatnonzero(seg > 0)
        p[ix] = 1 / (1 + np.exp(-pred(torch.from_numpy(ix).to(DEV))))
        np.save(f, p)
    json.dump(dict(tag=tag, kind=kind, K=K, d=d, lr=lr, seed=seed, valid_ap=best, epochs=len(log), log=log, seconds=round(time.time() - t0, 1), device=DEV), open(m, "w"))
    print(f"{tag}: 验证 AP {best:.4f}，{len(log)} 轮，{time.time()-t0:.0f} 秒", flush=True)
    return best, p


def lgb_seed(name, X, cols, y, seg, seed):
    f = D12 / f"{name}_s{seed}.npy"
    if f.exists():
        return np.load(f)
    import logging
    import lightgbm as lgb
    q_ = logging.getLogger("lgb"); q_.setLevel(logging.ERROR); lgb.register_logger(q_)
    t = time.time()
    P = dict(objective="binary", metric="auc", learning_rate=.03, num_leaves=127, min_child_samples=100, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., max_cat_to_onehot=4, cat_smooth=50, seed=seed, deterministic=True, force_row_wise=True, verbose=-1, num_threads=0 if not SMOKE else 4)
    a = lgb.Dataset(X.loc[seg == 0, cols], y[seg == 0], categorical_feature=[c for c in CAT if c in cols])
    b = lgb.Dataset(X.loc[seg == 1, cols], y[seg == 1], reference=a)
    m = lgb.train(P, a, 3000 if not SMOKE else 50, valid_sets=[b], callbacks=[lgb.early_stopping(150, verbose=False)])
    p = np.full(len(y), np.nan, "float32")
    p[seg > 0] = m.predict(X.loc[seg > 0, cols], num_iteration=m.best_iteration)
    np.save(f, p)
    print(f"{name} 种子 {seed}: {m.best_iteration} 轮，{time.time()-t:.0f} 秒", flush=True)
    return p


def main():
    print("设备：", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU（没有可用显卡）", "| torch", torch.__version__, flush=True)
    df, seg, X, seq = prepare()
    y, amt, day = df.isFraud.to_numpy(), df.TransactionAmt.to_numpy(float), np.floor(df.TransactionDT.to_numpy() / 86400)
    raw = RAW_NUM + ROW_NUM + CAT
    P = {"LightGBM 原始字段": [lgb_seed("L0", X, raw, y, seg, s) for s in SEEDS], "LightGBM + 严格历史": [lgb_seed("L1", X, raw + ANCHOR + HIST, y, seg, s) for s in SEEDS]}
    D = NNData(df, X, seq, y, seg)
    n_hist, known = X.u_n.to_numpy(), X.u_known.to_numpy()
    del X
    for k in ("num", "cat", "t", "ev", "dev", "seq", "y"):
        setattr(D, k, getattr(D, k).to(DEV))
    rows, best = [], {}
    for lab, kind, Ks in (("神经网络，无序列", "mlp", [0]), ("GRU", "gru", [10, 20]), ("Transformer", "tfm", [20])):
        c = []
        for K in Ks:
            for d in ((64, 128) if kind != "mlp" else (64,)):
                for lr in (1e-3, 5e-4):
                    a, _ = fit(f"tune_{kind}_K{K}_d{d}_lr{lr:g}", D, kind, K, d, lr, 42, y, seg, predict=False)
                    c.append((a, K, d, lr)); rows.append(dict(model=lab, K=K, width=d, lr=lr, valid_ap=a))
        best[lab] = (kind,) + max(c)[1:]
    T = pd.DataFrame(rows)
    T["chosen"] = [best[r.model][1:] == (r.K, r.width, r.lr) for r in T.itertuples()]
    print(save_csv(T, "12_tuning.csv").round(4).to_string(), flush=True)
    for lab, (kind, K, d, lr) in best.items():
        P[lab] = [fit(f"{kind}_K{K}_d{d}_lr{lr:g}_s{s}", D, kind, K, d, lr, s, y, seg)[1] for s in SEEDS]
    va, ca, te = (seg == i for i in (1, 2, 3))
    R = [dict(model=m, seed=s, valid_ap=AP(y[va], p[va]), **report(y[te], p[te], amt[te])) for m, L in P.items() for s, p in zip(SEEDS, L)]
    R = save_csv(pd.DataFrame(R), "12_seeds.csv")
    H = {"全部": te, "没有 uid": te & (known == 0), "新 uid（无历史）": te & (known == 1) & (n_hist == 0), "历史 1-4 笔": te & (n_hist >= 1) & (n_hist < 5), "历史 5 笔以上": te & (n_hist >= 5), "历史 20 笔以上": te & (n_hist >= 20)}
    g_ = []
    for g, z in H.items():
        if y[z].sum() == 0:                                # 小样本里某些组可能没有欺诈
            continue
        u, v = ([AP(y[z], p[z]) for p in P[m]] for m in ("LightGBM 原始字段", "LightGBM + 严格历史"))
        d = np.subtract(v, u)
        g_.append(dict(group=g, n=int(z.sum()), fraud=int(y[z].sum()), ap_raw_mean=np.mean(u), ap_history_mean=np.mean(v), gain_mean=d.mean(), gain_min=d.min(), gain_max=d.max(), seeds_better=int((d > 0).sum()), seeds=len(d)))
    print(save_csv(pd.DataFrame(g_), "12_history_groups.csv").round(4).to_string(), flush=True)
    E = {m: np.where(np.isnan(L[0]), np.nan, 1 / (1 + np.exp(-np.mean([lz(np.nan_to_num(p, nan=.5)) for p in L], 0)))) for m, L in P.items()}
    main_ = E["LightGBM + 严格历史"]
    S = []
    for m, g in R.groupby("model", sort=False):
        b = day_bootstrap(y[te], E[m][te], main_[te], day[te], 300 if not SMOKE else 20) if m != "LightGBM + 严格历史" else dict(delta_ap=0., lo95=0., hi95=0., days_better=0, days=0)
        S.append(dict(model=m, seeds=len(g), test_ap_mean=g.ap.mean(), test_ap_sd=g.ap.std(), test_ap_min=g.ap.min(), test_ap_max=g.ap.max(), p1_mean=g["p@1%"].mean(), r5_mean=g["r@5%"].mean(), ensemble_ap=AP(y[te], E[m][te]), ens_vs_main=b["delta_ap"], lo95=b["lo95"], hi95=b["hi95"], device=DEV))
    pd.set_option("display.width", 220)
    print(save_csv(pd.DataFrame(S), "12_seed_summary.csv").round(4).to_string(), flush=True)
    F = []
    for m in ("GRU", "Transformer"):
        q = [main_, E[m]]
        l = LogisticRegression(C=1e4, max_iter=500).fit(np.c_[tuple(lz(v[va]) for v in q)], y[va])
        u = np.full(len(y), np.nan); i = seg > 0
        u[i] = l.predict_proba(np.c_[tuple(lz(v[i]) for v in q)])[:, 1]
        for sn, z in (("calib", ca), ("test", te)):
            F.append(dict(fusion=f"LightGBM 集成 + {m} 集成", segment=sn, weight_lgb=l.coef_[0, 0], weight_nn=l.coef_[0, 1], **day_bootstrap(y[z], u[z], main_[z], day[z], 300 if not SMOKE else 20)))
    F = pd.DataFrame(F)
    F["adopt_by_rule"] = [r.segment == "calib" and r.lo95 > 0 for r in F.itertuples()]
    print(save_csv(F, "12_fusion.csv").round(4).to_string())
    from plot_style import C as PC, plt
    fig, ax = plt.subplots(figsize=(8, 3.9))
    names = list(P)[::-1]
    for i, m in enumerate(names):
        v = R[R.model == m].ap
        ax.scatter(v, [i] * len(v), s=36, color=PC[0] if "Light" in m else PC[1], alpha=.75, edgecolor="white", zorder=3)
        ax.plot([v.mean()] * 2, [i - .25, i + .25], color="#191919", lw=2)
        ax.text(v.max() + .004, i, f"{v.mean():.3f} ± {v.std():.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_xlim(R.ap.min() - .02, R.ap.max() + .05)
    ax.set_xlabel("测试期平均精确率（每个点是一个随机种子，竖线是均值）"); ax.set_title(f"调参并换 {len(SEEDS)} 个随机种子之后")
    fig.tight_layout(); fig.savefig(OUT / "fig8_seeds.png"); plt.close(fig)
    print("完成")


if __name__ == "__main__":
    main()
