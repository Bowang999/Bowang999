# -*- coding: utf-8 -*-
"""第 13 步：换随机种子后，成本决策还省不省。不训练，只用第 12 步存下的 5 个种子的 LightGBM + 历史分数。
每个种子单独走一遍第 8 步的流程：校准期前半拟合校准器，后半选校准方法、阈值和 λ，锁定后在测试期算成本。
补充分析，在看过种子 42 的测试结果之后做；主结果仍用种子 42，不按这张表换种子。"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from fraud_lib import *
from fraud_policy import *
from s08_fraud_decision import calibrate, fit_lam, fit_tier, fit_two

SEEDS = [42, 43, 44, 45, 46] if not SMOKE else [42, 43]


def main():
    df = load_raw()
    seg = split_time(df.TransactionDT)
    y, a = df.isFraud.to_numpy(), df.TransactionAmt.to_numpy(float)
    day = np.floor(df.TransactionDT.to_numpy() / 86400).astype(int)
    cost, share = Cost(CFG), CFG["review_capacity_share"]
    T = seg == 3
    yt, at, dt = y[T], a[T], day[T]
    U = np.unique(dt)
    nd = np.array([(dt == u).sum() for u in U])
    J = np.random.default_rng(42).integers(0, len(U), (2000, len(U)))
    rows = []
    for sd in SEEDS:
        s = np.load(CACHE / "seeds" / f"L1_s{sd}.npy").astype(float)
        C, A, B, *_ = calibrate(s, y, seg, day)
        best = min(C, key=lambda k: log_loss(y[B], np.clip(C[k][B], 1e-6, 1 - 1e-6)))
        p = C[best]
        pb, ab, yb, pt = p[B], a[B], y[B], p[T]
        cap = int(round(share * B.sum() / len(np.unique(day[B]))))
        t2 = fit_two(pb, ab, yb, cost)
        tl, th = fit_tier(pb, ab, yb, t2, cost, share)
        lam = fit_lam(pb, ab, share, cost)
        q1, l1 = outcome(apply_capacity(*decide_tier(pt, tl, th, t2), dt, cap), yt, at, cost)
        q2, l2 = outcome(apply_capacity(*decide_cost(pt, at, cost, lam), dt, cap), yt, at, cost)
        z = np.array([(l2 - l1)[dt == u].sum() for u in U])
        d = z[J].sum(1) / nd[J].sum(1) * 1e4
        c1, c2 = q1["cost_per_10k"], q2["cost_per_10k"]
        rows.append(dict(seed=sd, calibration=best, daily_review_cap=cap, two_way_threshold=t2, tier_low=tl, tier_high=th, lam=lam, tier_cost_per_10k=c1, cost_policy_per_10k=c2, saving_per_10k=c1 - c2, saving_share=1 - c2 / c1, saving_lo95=-np.quantile(d, .975), saving_hi95=-np.quantile(d, .025), days_cheaper=int((z < 0).sum()), days=len(U),
                         tier_false_block=q1["false_block_rate"], cost_false_block=q2["false_block_rate"], tier_fraud_amount_stopped=q1["fraud_amount_stopped"], cost_fraud_amount_stopped=q2["fraud_amount_stopped"]))
    R = save_csv(pd.DataFrame(rows), "13_policy_seeds.csv")
    pd.set_option("display.width", 220)
    print(R.round(4).to_string())
    print(f"节省比例：{R.saving_share.min():.1%} 到 {R.saving_share.max():.1%}，均值 {R.saving_share.mean():.1%}")


if __name__ == "__main__":
    main()
