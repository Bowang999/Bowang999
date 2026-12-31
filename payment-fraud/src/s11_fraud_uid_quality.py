# -*- coding: utf-8 -*-
"""第 11 步：代理用户（uid）拼错，对模型效果有多大影响。补充分析，在主模型冻结之后做，不改变主模型。
(1) 观察：把测试期交易按 uid 质量分组，比较“原始字段”与“加历史”两个模型。
(2) 换拼法：把 uid 拼得更粗、更细，或把开卡日只差 1 天的合并，各自重新计算历史特征并重新训练。
(3) 人为弄坏：主模型不变，在测试期随机拆开或错误合并一部分 uid，看效果掉多少。
分组用到了整段数据里的卡字段是否矛盾，只用于事后分析，不进入任何特征。可断点续跑。"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_lib import *
import s07_fraud_models as S7
from s07_fraud_models import lgbm

T0 = time.time()
UC = CACHE / "uid"                 # 本步的模型与缓存单独放，免得混进第 7 步的消融表
UC.mkdir(exist_ok=True)


def AP(y, p):
    return float(average_precision_score(y, p)) if 0 < np.sum(y) < len(y) else float("nan")


def cards(df, cols):
    return df[cols].astype(str).agg("_".join, axis=1)


def variants(df, uid):
    """返回 {名称: uid 序列}。None 表示没有 uid。"""
    ok = uid.notna()
    day = np.floor(df.TransactionDT / 86400 - df.D1)
    V = {"更粗：只用卡号+地址": (df.card1.astype(int).astype(str) + "_" + df.addr1.fillna(-1).astype(int).astype(str)).where(df.addr1.notna(), None)}
    V["更细：再加 card2、card5、card6、邮箱"] = (uid.astype(str) + "_" + cards(df, ["card2", "card5", "card6", "P_emaildomain"])).where(ok, None)
    k = pd.DataFrame({"u": uid, "b": cards(df, ["card1", "addr1", "card2", "card5"]), "d": day})[ok].drop_duplicates("u").sort_values(["b", "d"])
    # 开卡日只差 1 天的相邻 uid 两两合并；一条链上每两个并成一个，避免把很多天串成一个人
    near = ((k.b == k.b.shift()) & (k.d - k.d.shift() == 1)).to_numpy()
    lead, prev = {}, False
    u = k.u.to_numpy()
    for i in range(len(u)):
        if near[i] and not prev:
            lead[u[i]] = u[i - 1]; prev = True
        else:
            prev = False
    V["合并开卡日相差 1 天的 uid"] = uid.map(lambda x: lead.get(x, x) if x is not None else None)
    return V


def figure():
    from plot_style import C as PC, plt
    D, G = pd.read_csv(OUT / "11_uid_damage.csv"), pd.read_csv(OUT / "11_uid_groups.csv")
    base = G.ap_raw.iloc[0]
    fig, ax = plt.subplots(figsize=(7.4, 4))
    for i, kind in enumerate(("拆开", "错误合并")):
        z = D[D.damage.isin(["不弄坏", kind])]
        ax.plot(z.share * 100, z.ap, color=PC[i], marker="o", ms=5, label=f"随机{kind}一部分用户")
    ax.axhline(base, color="#9a9a9a", ls="--", lw=1.2)
    ax.text(40, base + .0004, "完全不用历史", ha="right", fontsize=9, color="#666666")
    ax.set_xlabel("被弄坏的代理用户比例（%）"); ax.set_ylabel("测试期平均精确率（纵轴不从 0 开始）")
    ax.set_title(f"随机弄坏一部分代理用户，平均精确率最多下降 {-D.delta_ap.min():.4f}"); ax.legend(loc="center right")
    fig.tight_layout(); fig.savefig(OUT / "fig7_uid_damage.png"); plt.close(fig)


def main(budget=1e9):
    df = load_raw()
    y, seg = df.isFraud.to_numpy(), split_time(df.TransactionDT)
    X = pd.read_parquet(CACHE / "features.parquet")
    meta = json.load(open(CACHE / "meta_L1.json"))
    te, amt = seg == 3, df.TransactionAmt.to_numpy(float)
    uid, dev = make_keys(df)
    L0, L1 = np.load(CACHE / "pred_L0.npy"), np.load(CACHE / "pred_L1.npy")
    # ---- (1) 分组
    ok = uid.notna()
    g = df.assign(uid=uid)[ok].groupby("uid")
    conf = (g[["card2", "card5", "card6", "addr2"]].nunique() > 1).any(axis=1)
    k = pd.DataFrame({"u": uid, "b": cards(df, ["card1", "addr1", "card2", "card5"]), "d": np.floor(df.TransactionDT / 86400 - df.D1)})[ok].drop_duplicates("u").sort_values(["b", "d"])
    a, b = (k.b == k.b.shift()) & (k.d - k.d.shift() == 1), (k.b == k.b.shift(-1)) & (k.d.shift(-1) - k.d == 1)
    split = set(k.u[a | b])
    m_, s_ = uid.map(conf).fillna(False).to_numpy(bool), uid.isin(split).to_numpy()
    h = X.u_n.to_numpy() >= 1
    G = {"全部测试交易": te, "没有 uid": te & ~ok.to_numpy(), "有 uid 且有历史": te & ok.to_numpy() & h, "　看起来正常": te & ok.to_numpy() & h & ~m_ & ~s_, "　疑似误合并（卡字段矛盾）": te & h & m_, "　疑似误拆分（有只差 1 天的邻居）": te & h & s_ & ~m_}
    r = [dict(group=n, n=int(z.sum()), share=z.sum() / te.sum(), fraud=int(y[z].sum()), fraud_rate=y[z].mean() if z.any() else np.nan, ap_raw=AP(y[z], L0[z]), ap_history=AP(y[z], L1[z]), gain=AP(y[z], L1[z]) - AP(y[z], L0[z])) for n, z in G.items()]
    pd.set_option("display.width", 200)
    print(save_csv(pd.DataFrame(r), "11_uid_groups.csv").round(4).to_string(), flush=True)
    # ---- (2) 换拼法，重新训练
    day = np.floor(df.TransactionDT.to_numpy() / 86400)
    cols, V, rows = meta["cols"], variants(df, uid), []
    n_of = lambda u: (int(u.nunique()), float((u.map(u.value_counts()) > 1).mean()))
    rows.append(dict(uid_rule="现用：卡号+地址+开卡日", n_uid=n_of(uid)[0], share_in_multi=n_of(uid)[1], **report(y[te], L1[te], amt[te])))
    for i, (nme, u) in enumerate(V.items()):
        tag = f"UID{i}"
        if not (UC / f"pred_{tag}.npy").exists():
            if time.time() - T0 > budget:
                print("PAUSE", nme); sys.exit(3)
            Z = X.copy()
            H, _ = hist_features(df, u, dev)
            Z[HIST] = H[HIST].to_numpy()
            S7.CACHE = UC
            lgbm(tag, Z, cols, CAT, y, seg)
            del Z
        p = np.load(UC / f"pred_{tag}.npy")
        d = day_bootstrap(y[te], p[te], L1[te], day[te], 100)
        rows.append(dict(uid_rule=nme, n_uid=n_of(u)[0], share_in_multi=n_of(u)[1], **report(y[te], p[te], amt[te]), delta_ap_vs_current=d["delta_ap"], lo95=d["lo95"], hi95=d["hi95"], valid_ap=float(AP(y[seg == 1], p[seg == 1]))))
    print(save_csv(pd.DataFrame(rows), "11_uid_rules.csv")[["uid_rule", "n_uid", "share_in_multi", "ap", "p@1%", "r@5%", "delta_ap_vs_current", "lo95", "hi95"]].round(4).to_string(), flush=True)
    # ---- (3) 人为弄坏：从测试期开始，按 uid 随机挑选一部分
    bst, rows = load_booster(CACHE / "model_L1.txt"), [dict(damage="不弄坏", share=0.0, ap=AP(y[te], L1[te]))]
    U = uid[ok].unique()
    for kind in ("拆开", "错误合并"):
        for sh in (.05, .10, .20, .40):
            f = UC / f"uid_damage_{kind}_{int(sh*100)}.json"
            if not f.exists():
                if time.time() - T0 > budget:
                    print("PAUSE", kind, sh); sys.exit(3)
                rng = np.random.default_rng(CFG["seed"])
                pick = rng.choice(U, int(len(U) * sh), replace=False)
                w = uid.isin(set(pick)).to_numpy()
                v = uid.to_numpy(object).copy()
                if kind == "拆开":                          # 每笔随机分到两个假用户之一
                    v[w] = [f"{x}#{c}" for x, c in zip(v[w], rng.integers(0, 2, w.sum()))]
                else:                                       # 两两随机合并成一个人
                    half = len(pick) // 2
                    mp = dict(zip(pick[half:2 * half], pick[:half]))
                    v[w] = [mp.get(x, x) for x in v[w]]
                H, _ = hist_features(df, pd.Series(v, index=df.index), dev)
                Z = X[te].copy()
                Z[HIST] = H.loc[te, HIST].to_numpy()
                json.dump(float(AP(y[te], bst.predict(Z[cols]))), open(f, "w"))
            rows.append(dict(damage=kind, share=sh, ap=json.load(open(f))))
    D = pd.DataFrame(rows)
    D["delta_ap"] = D.ap - D.ap.iloc[0]
    print(save_csv(D, "11_uid_damage.csv").round(4).to_string())
    figure()


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9)
