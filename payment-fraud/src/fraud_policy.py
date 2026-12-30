# -*- coding: utf-8 -*-
"""放行 / 人审 / 自动拦截：期望成本与策略。成本参数是情景假设（configs/fraud_v2.json）。
  放行   = p·(A·损失比例 + 拒付手续费)
  拦截   = (1-p)·(A·毛利率 + 误拦摩擦)
  人审   = 审核费 + p·(1-灵敏度)·放行欺诈损失 + (1-p)·(1-特异度)·误拦损失
送审不等于拦住：灵敏度 < 1 时仍会漏。"""
import numpy as np

ACT = ["pass", "review", "block"]


class Cost:
    def __init__(s, cfg, **kw):
        c = dict(cfg, **kw)
        s.lf, s.fee, s.m, s.fr, s.rv = c["cost_loss_fraction"], c["cost_chargeback_fee"], c["cost_margin"], c["cost_false_block_friction"], c["cost_review"]
        s.se, s.sp = c["review_sensitivity"], c["review_specificity"]

    def loss_fraud(s, a):
        return np.asarray(a, float) * s.lf + s.fee

    def loss_good(s, a):
        return np.asarray(a, float) * s.m + s.fr

    def expected(s, p, a):
        """返回 (n,3)：放行、人审、拦截的期望成本。p=0/1 时即事后成本（对审核员对错取期望）。"""
        p = np.asarray(p, float)
        F, G = s.loss_fraud(a), s.loss_good(a)
        return np.stack([p * F, s.rv + p * (1 - s.se) * F + (1 - p) * (1 - s.sp) * G, (1 - p) * G], -1)


def decide_cost(p, a, cost, lam=0.0):
    """返回 (首选动作, 备用动作)。人审要比最好的非人审方案省下超过 λ 才送审；备用动作 = 放行与拦截中便宜的。"""
    E = cost.expected(p, a)
    alt = np.where(E[..., 0] <= E[..., 2], 0, 2)
    return np.where(np.minimum(E[..., 0], E[..., 2]) - E[..., 1] > lam, 1, alt), alt


def decide_tier(p, tl, th, t_fb):
    p = np.asarray(p)
    return np.where(p >= th, 2, np.where(p >= tl, 1, 0)), np.where(p >= t_fb, 2, 0)


def apply_capacity(pref, fallback, day, cap):
    """按时间顺序占用当天人审名额；名额用完后走备用动作。不使用当天后续交易的信息。"""
    out = pref.copy()
    for d in np.unique(day):
        i = np.flatnonzero((day == d) & (pref == 1))
        out[i[cap:]] = fallback[i[cap:]]
    return out


def outcome(act, y, a, cost, w=None):
    y, a = np.asarray(y, float), np.asarray(a, float)
    w = np.ones(len(y)) if w is None else w
    R = cost.expected(y, a)[np.arange(len(y)), act] * w
    F = w * y
    n, bl, rv = w.sum(), act == 2, act == 1
    good = w * (1 - y)
    return dict(auto_block_rate=(w * bl).sum() / n, review_rate=(w * rv).sum() / n, auto_block_precision=(F * bl).sum() / (w * bl).sum() if bl.any() else np.nan,
                false_block_rate=((good * bl).sum() + (good * rv).sum() * (1 - cost.sp)) / good.sum(), fraud_sent_to_action=(F * (bl | rv)).sum() / F.sum(),
                fraud_stopped=((F * bl).sum() + cost.se * (F * rv).sum()) / F.sum(), fraud_amount_stopped=((F * a * bl).sum() + cost.se * (F * a * rv).sum()) / (F * a).sum(), cost_per_10k=R.sum() / n * 1e4), R
