# -*- coding: utf-8 -*-
"""第 8 步：校准与成本决策。校准期前半段拟合校准器，后半段选校准方法、阈值和 λ；全部锁定后在测试期评估一次。"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from fraud_lib import *
from fraud_policy import *
from s07_fraud_models import lz


# ---- 下面四个函数只用校准期数据；第 13 步对 5 个种子各调用一遍
def calibrate(s, y, seg, day):
    """校准期前半拟合校准器。返回 (各方法的概率, 前半, 后半, 后半第一天, platt, isotonic)。"""
    ca = np.flatnonzero(seg == 2)
    dm = day[ca[len(ca) // 2]]
    A, B = (seg == 2) & (day < dm), (seg == 2) & (day >= dm)
    platt = LogisticRegression(C=1e6).fit(lz(s[A])[:, None], y[A])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(s[A], y[A])
    C = {"none": s, "platt": np.where(np.isnan(s), np.nan, platt.predict_proba(lz(np.nan_to_num(s, nan=.5))[:, None])[:, 1]), "isotonic": np.where(np.isnan(s), np.nan, iso.predict(np.nan_to_num(s, nan=0)))}
    return C, A, B, dm, platt, iso


def fit_two(pb, ab, yb, cost):
    grid = np.unique(np.quantile(pb, np.r_[np.linspace(.5, .99, 50), np.linspace(.99, .9999, 60)]))
    return float(min(grid, key=lambda t: outcome(np.where(pb >= t, 2, 0), yb, ab, cost)[0]["cost_per_10k"]))


def fit_tier(pb, ab, yb, t2, cost, share):
    """对每个拦截线 th，送审下限取“送审份额恰好等于上限”的分位数（另含不送审），按校准期后半成本选最优。"""
    b, o = None, (1.1, t2)
    for th in np.r_[np.quantile(pb, np.linspace(.70, .9999, 300)), 1.1]:
        above = (pb >= th).mean()
        for u in (0, share / 2, share):
            tl = th if u == 0 else float(np.quantile(pb, max(0.0, 1 - above - u)))
            v = outcome(np.where(pb >= th, 2, np.where(pb >= tl, 1, 0)), yb, ab, cost)[0]["cost_per_10k"]
            if b is None or v < b:
                b, o = v, (tl, float(th))
    return o


def fit_lam(pb, ab, share, cost):
    E = cost.expected(pb, ab)
    g = np.sort(np.minimum(E[:, 0], E[:, 2]) - E[:, 1])[::-1]
    k = int(share * len(g))
    return np.inf if k == 0 else max(0.0, float(g[k]))


def main():
    df = load_raw()
    seg = split_time(df.TransactionDT)
    y, a = df.isFraud.to_numpy(), df.TransactionAmt.to_numpy(float)
    day = np.floor(df.TransactionDT.to_numpy() / 86400).astype(int)
    ch = json.load(open(OUT / "07_chosen.json", encoding="utf-8"))
    s = np.load(CACHE / f"pred_{ch['main']}.npy").astype(float)
    C, A, B, dm, platt, iso = calibrate(s, y, seg, day)
    T = seg == 3
    r = [dict(method=k, segment=n, logloss=log_loss(y[m], np.clip(p[m], 1e-6, 1 - 1e-6)), brier=brier_score_loss(y[m], p[m]), mean_pred=p[m].mean(), actual=y[m].mean(), ap=report(y[m], p[m], a[m])["ap"]) for k, p in C.items() for n, m in (("校准期后半", B), ("测试期", T))]
    R = save_csv(pd.DataFrame(r), "08_calibration.csv")
    print(R.round(5).to_string())
    best = R[R.segment == "校准期后半"].sort_values("logloss").method.iloc[0]
    p = C[best]
    # ---- 锁定参数
    cost = Cost(CFG)
    cap_share = CFG["review_capacity_share"]
    cap = int(round(cap_share * B.sum() / len(np.unique(day[B]))))
    pb, ab, yb, db = p[B], a[B], y[B], day[B]
    t2 = fit_two(pb, ab, yb, cost)
    tl, th = fit_tier(pb, ab, yb, t2, cost, cap_share)
    lam = fit_lam(pb, ab, cap_share, cost)
    lock = dict(model=ch["main"], calibration=best, platt=[float(platt.coef_[0, 0]), float(platt.intercept_[0])], two_way_threshold=t2, tier_low=float(tl), tier_high=float(th), lam=lam, daily_review_cap=cap, cap_share=cap_share, fitted_on=f"校准期后半（第 {dm} 天起）", iso_x=iso.X_thresholds_.tolist(), iso_y=iso.y_thresholds_.tolist())
    json.dump(lock, open(OUT / "08_locked_policy.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({k: v for k, v in lock.items() if not k.startswith("iso")})
    pt, at, yt, dt = p[T], a[T], y[T], day[T]

    def policies(cost, cap, share, tl, th, lam):
        o = {"全部放行": np.zeros(len(yt), int), "单阈值自动拦截（无人审）": np.where(pt >= t2, 2, 0)}
        x, f = decide_tier(pt, tl, th, t2)
        o["三档固定阈值"] = apply_capacity(x, f, dt, cap)
        x, f = decide_cost(pt, at, cost, np.inf)
        o["按金额算期望成本（无人审）"] = x
        x, f = decide_cost(pt, at, cost, lam)
        o["按金额算期望成本（含人审）"] = apply_capacity(x, f, dt, cap)
        c1 = Cost(CFG, cost_margin=CFG["cost_margin"] * kappa, cost_false_block_friction=CFG["cost_false_block_friction"] * kappa)
        x, f = decide_cost(pt, at, c1, lam1)
        o["期望成本 + 误拦率≤1%（含人审）"] = apply_capacity(x, f, dt, cap)
        return o
    # 误拦率上限 1%：把误拦损失放大 κ 倍后再决策，κ 取校准期后半满足上限的最小值；评价仍用原始成本
    for kappa in np.arange(1, 60, .5):
        c1 = Cost(CFG, cost_margin=CFG["cost_margin"] * kappa, cost_false_block_friction=CFG["cost_false_block_friction"] * kappa)
        lam1 = fit_lam(pb, ab, cap_share, c1)
        if outcome(decide_cost(pb, ab, c1, lam1)[0], yb, ab, cost)[0]["false_block_rate"] <= .01:
            break
    print("误拦率≤1% 的 κ =", kappa)
    P = policies(cost, cap, cap_share, tl, th, lam)
    rows, L = [], {}
    for n, x in P.items():
        q, L[n] = outcome(x, yt, at, cost)
        rows.append(dict(policy=n, **q))
    D = save_csv(pd.DataFrame(rows), "08_policy_comparison.csv")
    print(D.round(4).to_string())
    # ---- 按天配对自助
    U = np.unique(dt)
    rng = np.random.default_rng(42)
    J = rng.integers(0, len(U), (2000, len(U)))
    nd = np.array([(dt == u).sum() for u in U])
    b = []
    for x_, y_ in (("按金额算期望成本（含人审）", "三档固定阈值"), ("按金额算期望成本（含人审）", "按金额算期望成本（无人审）"), ("三档固定阈值", "单阈值自动拦截（无人审）"), ("期望成本 + 误拦率≤1%（含人审）", "按金额算期望成本（含人审）"), ("按金额算期望成本（含人审）", "全部放行")):
        z = np.array([(L[x_] - L[y_])[dt == u].sum() for u in U])
        q = z[J].sum(1) / nd[J].sum(1) * 1e4
        b.append(dict(policy=x_, reference=y_, delta_cost_per_10k=z.sum() / nd.sum() * 1e4, lo95=np.quantile(q, .025), hi95=np.quantile(q, .975), days_cheaper=int((z < 0).sum()), days=len(U)))
    print(save_csv(pd.DataFrame(b), "08_policy_bootstrap.csv").round(1).to_string())
    # ---- 审核容量 × 审核质量
    rows = []
    for se, sp in CFG["review_quality_grid"]:
        c = Cost(CFG, review_sensitivity=se, review_specificity=sp)
        for sh in CFG["capacity_grid"]:
            k = int(round(sh * B.sum() / len(np.unique(day[B]))))
            l = fit_lam(pb, ab, sh, c)
            x, f = decide_cost(pt, at, c, l)
            rows.append(dict(review_sensitivity=se, review_specificity=sp, capacity_share=sh, daily_cap=k, lam=l, **outcome(apply_capacity(x, f, dt, k), yt, at, c)[0]))
    G = save_csv(pd.DataFrame(rows), "08_capacity_quality.csv")
    print(G.pivot(index="capacity_share", columns=["review_sensitivity", "review_specificity"], values="cost_per_10k").round(0).to_string())
    # ---- 成本参数敏感性：每次只改一个假设，重新算 λ（阈值也重新在校准期后半选）
    rows = []
    for nme, kw in (("基准", {}), ("误拦摩擦 ×3", dict(cost_false_block_friction=30.)), ("误拦摩擦 ÷3", dict(cost_false_block_friction=10 / 3)), ("审核费 ×3", dict(cost_review=9.)), ("审核费 ÷3", dict(cost_review=1.)), ("欺诈只损失一半", dict(cost_loss_fraction=.5)), ("毛利率 10%", dict(cost_margin=.10))):
        c = Cost(CFG, **kw)
        x, f = decide_cost(pt, at, c, fit_lam(pb, ab, cap_share, c))
        w = outcome(apply_capacity(x, f, dt, cap), yt, at, c)[0]
        l2, h2 = fit_tier(pb, ab, yb, t2, c, cap_share)
        x, f = decide_tier(pt, l2, h2, t2)
        v = outcome(apply_capacity(x, f, dt, cap), yt, at, c)[0]
        rows.append(dict(scenario=nme, cost_policy=w["cost_per_10k"], tier_policy=v["cost_per_10k"], pass_all=outcome(np.zeros(len(yt), int), yt, at, c)[0]["cost_per_10k"], auto_block_rate=w["auto_block_rate"], review_rate=w["review_rate"], false_block_rate=w["false_block_rate"], fraud_stopped=w["fraud_stopped"]))
    print(save_csv(pd.DataFrame(rows), "08_cost_sensitivity.csv").round(4).to_string())
    # ---- 情景：欺诈率漂移、审核资源减半
    rows = []
    for k in (.5, 1., 2., 3.):
        w = np.where(yt == 1, k, 1.)
        for adj in (False, True):
            z = lz(pt) + (np.log(k) if adj else 0)
            q = 1 / (1 + np.exp(-z))
            for cc in (cap, cap // 2):
                x, f = decide_cost(q, at, cost, lam)
                rows.append(dict(fraud_odds_multiplier=k, prior_corrected=adj, daily_cap=cc, **outcome(apply_capacity(x, f, dt, cc), yt, at, cost, w)[0]))
    print(save_csv(pd.DataFrame(rows), "08_drift_scenarios.csv")[["fraud_odds_multiplier", "prior_corrected", "daily_cap", "auto_block_rate", "review_rate", "fraud_stopped", "false_block_rate", "cost_per_10k"]].round(4).to_string())
    # ---- 分周漂移：预测与实际、分数 PSI
    e = np.r_[-np.inf, np.unique(np.quantile(s[B], np.arange(.1, 1, .1))), np.inf]
    h = lambda v: np.clip(np.histogram(v, e)[0] / len(v), 1e-4, None)
    x = P["按金额算期望成本（含人审）"]
    rows = []
    for u in np.unique(dt // 7):
        m = dt // 7 == u
        q = outcome(x[m], yt[m], at[m], cost)[0]
        rows.append(dict(week=int(u), n=int(m.sum()), actual_fraud=yt[m].mean(), predicted=pt[m].mean(), actual_to_predicted=yt[m].mean() / pt[m].mean(), score_psi=float(((h(s[T][m]) - h(s[B])) * np.log(h(s[T][m]) / h(s[B]))).sum()), **q))
    print(save_csv(pd.DataFrame(rows), "08_weekly_drift.csv").round(4).to_string())
    # ---- 手算样例：测试期第一笔被送审的交易
    i = int(np.flatnonzero(x == 1)[0])
    E = cost.expected(pt[i], at[i])
    ex = dict(TransactionID=int(df.TransactionID.to_numpy()[T][i]), amount=at[i], raw_score=float(s[T][i]), p=float(pt[i]), loss_if_fraud_passed=float(cost.loss_fraud(at[i])), loss_if_good_blocked=float(cost.loss_good(at[i])), cost_pass=E[0], cost_review=E[1], cost_block=E[2], saving_vs_best_non_review=min(E[0], E[2]) - E[1], lam=lam, action=ACT[x[i]], is_fraud_label=int(yt[i]))
    save_csv(pd.DataFrame([dict(item=k, value=v) for k, v in ex.items()]), "08_worked_example.csv")
    print(ex)
    np.savez(CACHE / "policy_test.npz", p=pt, act=x, day=dt)


if __name__ == "__main__":
    main()
