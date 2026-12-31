# -*- coding: utf-8 -*-
"""第 14、15 步共用：锁定、核对、按第 8/13 步的流程定规则并在测试期执行。
排练用环境变量 FRAUD_REHEARSE=1：标签全部随机打乱，结果写到缓存里，不碰正式位置。"""
import datetime
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from config import CACHE_ROOT
from fraud_lib import *
from fraud_policy import *
from s08_fraud_decision import calibrate, fit_lam, fit_tier, fit_two

REH = os.environ.get("FRAUD_REHEARSE") == "1"
FX = CACHE_ROOT / ("extra_rehearsal" if REH else "extra")          # 新训练的分数
DST = FX / "results" if REH else RESULTS / "fraud_extra"
SEEDS = [42, 43, 44, 45, 46]
CAP = 50
SRC_ = ROOT / "src"
DEP = [ROOT / "docs" / "补充检验方案.md", ROOT / "configs" / "fraud_v2.json"] + [SRC_ / f for f in ("fraud_extra.py", "s14_label_delay.py", "s15_new_fraudsters.py", "fraud_lib.py", "fraud_policy.py", "s08_fraud_decision.py")] + [OUT / "13_policy_seeds.csv", CACHE / "raw.parquet", CACHE / "features.parquet"] + [CACHE / "seeds" / f"L1_s{s}.npy" for s in SEEDS]


def digest():
    f = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".md", ".json") else p.read_bytes()
    return {p.name: hashlib.sha256(f(p)).hexdigest() for p in DEP}


def lock():
    DST.mkdir(parents=True, exist_ok=True)
    f = DST / "LOCK.json"
    assert not f.exists(), "已经锁定过"
    f.write_text(json.dumps(dict(locked_at_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"), sha256=digest()), ensure_ascii=False, indent=1), encoding="utf-8")
    print("已锁定", f)


def guard(prefix):
    """正式运行前：必须锁定、锁定后没变过、还没有结果。"""
    for d in (DST, FX):
        d.mkdir(parents=True, exist_ok=True)
    if REH:
        return
    f = DST / "LOCK.json"
    assert f.exists(), "先锁定： python fraud_extra.py lock"
    old, now = json.loads(f.read_text(encoding="utf-8"))["sha256"], digest()
    assert old == now, f"锁定后变过：{[k for k in old if old[k] != now[k]]}"
    assert not list(DST.glob(prefix + "*")), "已有正式结果，只算一次"


def put(df, name):
    df.to_csv(DST / name, index=False, encoding="utf-8-sig")
    return df


def load():
    df = load_raw()
    seg = split_time(df.TransactionDT)
    y, a = df.isFraud.to_numpy(), df.TransactionAmt.to_numpy(float)
    if REH:
        y = np.random.default_rng(0).permutation(y)
    return df, seg, y, a, np.floor(df.TransactionDT.to_numpy() / 86400).astype(int)


def policy(s, seg, y, a, day):
    """与第 13 步相同：seg==2 上校准、选规则，锁定后在 seg==3 上执行。返回测试期动作和逐笔成本。"""
    cost, share, T = Cost(CFG), CFG["review_capacity_share"], seg == 3
    C, A, B, *_ = calibrate(s, y, seg, day)
    best = min(C, key=lambda k: log_loss(y[B], np.clip(C[k][B], 1e-6, 1 - 1e-6)))
    p = C[best]
    pb, ab, yb, pt = p[B], a[B], y[B], p[T]
    t2 = fit_two(pb, ab, yb, cost)
    tl, th = fit_tier(pb, ab, yb, t2, cost, share)
    lam = fit_lam(pb, ab, share, cost)
    x1 = apply_capacity(*decide_tier(pt, tl, th, t2), day[T], CAP)
    x2 = apply_capacity(*decide_cost(pt, a[T], cost, lam), day[T], CAP)
    (q1, l1), (q2, l2) = outcome(x1, y[T], a[T], cost), outcome(x2, y[T], a[T], cost)
    return dict(calibration=best, act=x2, q_cost=q2, q_tier=q1, loss_cost=np.asarray(l2), loss_tier=np.asarray(l1))


def base_check(seg, y, a, day):
    """原做法 5 个种子重算，必须与第 13 步的正式表一致。"""
    P = {s: np.load(CACHE / "seeds" / f"L1_s{s}.npy").astype(float) for s in SEEDS}
    R = {s: policy(P[s], seg, y, a, day) for s in SEEDS}
    if not REH:
        t = pd.read_csv(OUT / "13_policy_seeds.csv").set_index("seed")
        d = max(max(abs(R[s]["q_cost"]["cost_per_10k"] - t.cost_policy_per_10k[s]), abs(R[s]["q_tier"]["cost_per_10k"] - t.tier_cost_per_10k[s])) for s in SEEDS)
        print("核对：5 个种子的成本与第 13 步最大相差", d, flush=True)
        assert d < 1e-6, "核对没过，停止"
    return P, R


def judge(lo, hi, per_seed):
    v = np.asarray(per_seed, float)
    same = max((v > 0).sum(), (v < 0).sum())
    return "有差别" if (lo > 0 or hi < 0) and same >= 4 else "看不出差别"


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["lock"] and not REH:
        lock()
