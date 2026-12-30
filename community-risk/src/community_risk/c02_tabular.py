# -*- coding: utf-8 -*-
"""节点特征基线与关系特征消融（LR、LightGBM）。三种设定：
随机=同一用户可同时在训练和测试；用户隔离=同用户不跨集，全图属性可见（传导式）；严格=用户隔离且只接入训练邻居。"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cm_lib import *

SETS = {"原始32维": None, "+度数": dict(attr=False), "+度数+邻域属性": {}, "只加邻域属性": dict(degree=False), "全部去掉同用户": dict(which=("rsr", "rtr")), "全部去掉同商家同星级": dict(which=("rur", "rtr")), "全部去掉同商家同月": dict(which=("rur", "rsr")), "只用同用户": dict(which=("rur",)), "打乱邻居属性(保留度数)": dict(shuffle=7)}


def fit(cfg, hp, F, y, p, seed=0):
    d = lgb.Dataset(F[p == 0], y[p == 0]); v = lgb.Dataset(F[p == 1], y[p == 1], reference=d)
    m = lgb.train({**cfg["lgb"], **hp, "metric": "average_precision", "seed": seed}, d, cfg["rounds"], [v], callbacks=[lgb.early_stopping(cfg["patience"], verbose=False)]); return m


def main(cfgp):
    t0 = time.time(); c = Ctx(cfgp); cfg = c.cfg; X, y, A, _ = load(); u, _e = users(A["rur"]); rows, sel, preds, imp = [], [], {}, []
    for mode in ("用户隔离", "随机", "严格"):
        for seed in cfg["split_seeds"]:
            p = split(y, cfg["ratio"], seed, None if mode == "随机" else u); te, dv = p == 2, p == 1; G = A if mode != "严格" else {k: restrict(M, p == 0) for k, M in A.items()}
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[p == 0], y[p == 0]); s = m.predict_proba(X)[:, 1]; rows.append({"设定": mode, "种子": seed, "模型": "LR 原始32维", "开发AP": full(y[dv], s[dv], [.01])["AP"], **full(y[te], s[te], cfg["k_rates"])}); preds[mode, seed, "LR 原始32维"] = s
            for nm, kw in SETS.items():
                if mode != "用户隔离" and nm not in ("原始32维", "+度数", "+度数+邻域属性"): continue
                if kw is None: F, cols = X, [f"x{i}" for i in range(32)]
                else: E, e = rel_features(X, G, **kw); F, cols = np.hstack([X, E]), [f"x{i}" for i in range(32)] + e
                if seed == cfg["split_seeds"][0]:   # 只在第一个切分的开发集上选超参数，其余切分沿用
                    b = None
                    for hp in cfg["lgb_grid"]:
                        q = fit(cfg, hp, F, y, p); a = full(y[dv], q.predict(F[dv]), [.01])["AP"]; sel.append({"设定": mode, "特征": nm, **hp, "开发AP": a, "轮数": q.best_iteration})
                        if b is None or a > b[0]: b = (a, hp, q)
                    SETS_HP[mode, nm] = b[1]; q = b[2]
                else: q = fit(cfg, SETS_HP[mode, nm], F, y, p)
                s = q.predict(F); rows.append({"设定": mode, "种子": seed, "模型": f"LGB {nm}", "开发AP": full(y[dv], s[dv], [.01])["AP"], **full(y[te], s[te], cfg["k_rates"])}); preds[mode, seed, f"LGB {nm}"] = s
                if mode == "用户隔离" and nm == "+度数+邻域属性" and seed == 0: imp = [{"特征": a, "增益": b} for a, b in sorted(zip(cols, q.feature_importance("gain")), key=lambda z: -z[1])[:30]]
            print(mode, seed, f"{time.time()-t0:.0f}s", flush=True)
    R = c.csv("02_tabular_all.csv", rows); c.csv("02_selection_log.csv", sel); c.csv("02_importance.csv", imp)
    num = ["AP", "AUC"] + [f"{a}@{r:.0%}" for r in cfg["k_rates"] for a in ("命中", "精确率", "召回")]; S = R.groupby(["设定", "模型"], sort=False)[num].agg(["mean", "std"]); S.columns = [f"{a}_{'均值' if b == 'mean' else '标准差'}" for a, b in S.columns]; c.csv("02_tabular_summary.csv", S.reset_index())
    print(S[["AP_均值", "AP_标准差", "AUC_均值", "命中@1%_均值", "召回@1%_均值", "召回@5%_均值"]].round(4).to_string())
    np.savez(c.cache / "pred_tabular.npz", **{"|".join(map(str, k)): v.astype(np.float32) for k, v in preds.items()}); c.time("c02 树模型", t0)


SETS_HP = {}
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
