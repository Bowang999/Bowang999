# -*- coding: utf-8 -*-
"""第 9 步：按时间逐笔回放，核对离线与在线是否一致，并测延迟。
(1) 从第一笔开始逐笔更新状态；测试期每一笔都比较特征、分数和决策（特征逐笔算，分数成批算，决策按到达顺序逐笔占用名额）。
(2) 用完整 score() 单笔接口（含解释）测端到端延迟；用 HTTP 在本机测并发 1 和 8；可选 Redis。
用法：python s09_fraud_replay.py [--latency 3000] [--redis redis://127.0.0.1:6379/0] [--part parity|latency]"""
import argparse
import platform
import threading
import time

import numpy as np
import pandas as pd
import psutil

from fraud_lib import *
from fraud_policy import decide_cost, apply_capacity
from fraud_service import FraudEngine, make_app

NEED = [c for c in BASE + ID_COLS[1:] if c != "isFraud"]


def events(df):
    d = df[NEED].astype(object).where(df[NEED].notna(), None)
    for r in d.itertuples(index=False, name=None):
        yield dict(zip(NEED, r))


def parity(df, seg):
    eng = FraudEngine()
    X = pd.read_parquet(CACHE / "features.parquet")
    first = int(np.flatnonzero(seg == 3)[0])
    t0, got, rows = time.time(), [], []
    for i, e in enumerate(events(df)):
        h, k = eng.fe.features(e)
        if i >= first:
            got.append([h[c] for c in HIST])
            rows.append(eng.row(e, h)[0])
        eng.fe.observe(e, k)
    sec = time.time() - t0
    G, W = np.array(got, "float32"), X[HIST].to_numpy("float32")[first:]
    r = []
    for j, c in enumerate(HIST):
        a, b = G[:, j], W[:, j]
        nan_ok = np.isnan(a) == np.isnan(b)
        d = np.abs(a - b) / np.maximum(np.abs(b), 1.0)
        r.append(dict(feature=c, compared=len(a), nan_mismatch=int((~nan_ok).sum()), max_rel_diff=float(np.nanmax(d)) if (~np.isnan(d)).any() else 0.0, share_diff_gt_1e4=float((np.nan_to_num(d) > 1e-4).mean())))
    R = save_csv(pd.DataFrame(r), "09_feature_parity.csv")
    print(R[(R.nan_mismatch > 0) | (R.max_rel_diff > 1e-4)].to_string() if ((R.nan_mismatch > 0) | (R.max_rel_diff > 1e-4)).any() else "全部历史特征一致（相对误差 ≤ 1e-4）")
    s = eng.model.predict(np.array(rows, "float32"), num_threads=4)
    off = np.load(CACHE / "pred_L1.npy")[first:]
    p, a = eng.prob(s), df.TransactionAmt.to_numpy(float)[first:]
    day = df.TransactionDT.to_numpy()[first:] // 86400
    x, f = decide_cost(p, a, eng.cost, eng.lock["lam"])
    on, offd = apply_capacity(x, f, day, eng.lock["daily_review_cap"]), np.load(CACHE / "policy_test.npz")["act"]
    out = dict(replayed_events=len(df), compared_events=len(s), replay_seconds=round(sec, 1), events_per_second_state_only=round(len(df) / sec), max_abs_score_diff=float(np.abs(s - off).max()), share_score_diff_gt_1e6=float((np.abs(s - off) > 1e-6).mean()), decision_mismatch=int((on != offd).sum()), entities=eng.fe.store.size(), peak_rss_mb=round(psutil.Process().memory_info().rss / 1e6))
    save_csv(pd.DataFrame([dict(item=k, value=v) for k, v in out.items()]), "09_parity_summary.csv")
    print(out)


def q(x):
    return dict(p50_ms=float(np.percentile(x, 50)), p95_ms=float(np.percentile(x, 95)), p99_ms=float(np.percentile(x, 99)), max_ms=float(np.max(x)))


def latency(df, seg, n, redis_url):
    rows, warm = [], 200
    first = int(np.flatnonzero(seg == 3)[0])
    hist = 60000 if not SMOKE else 5000
    sub = df.iloc[first - hist:first + warm + n]
    env = dict(cpu=platform.processor() or platform.machine(), logical_cpus=psutil.cpu_count(), gpu="未使用", history_events_loaded=hist, warmup_requests=warm)

    def ready(store=None):
        eng = FraudEngine(store)
        it = events(sub)
        for _ in range(hist):
            e = next(it)
            _, k = eng.fe.features(e)
            eng.fe.observe(e, k)
        return eng, list(it)
    for tag, ex in (("进程内 score()，含解释", True), ("进程内 score()，不算解释", False)):
        eng, ev = ready()
        l, m = [], []
        t = time.time()
        for i, e in enumerate(ev):
            z = time.perf_counter()
            o = eng.score(e, ex)
            if i >= warm:
                l.append((time.perf_counter() - z) * 1e3)
                m.append(o["model_ms"])
        rows += [dict(mode=tag, concurrency=1, requests=len(l), throughput_rps=1000 / np.mean(l), **q(l)), dict(mode="  其中：模型纯推理", concurrency=1, requests=len(m), throughput_rps=np.nan, **q(m))]
    # HTTP：同一进程里起 uvicorn，客户端走 127.0.0.1。并发时请求不保证按时间到达，较早的会被判为乱序，单独计数
    import httpx
    import uvicorn
    for cc in (1, 8):
        eng, ev = ready()
        srv = uvicorn.Server(uvicorn.Config(make_app(eng), host="127.0.0.1", port=8017 + cc, log_level="error"))
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        while not srv.started:
            time.sleep(.05)
        l, late, lk, it = [], [0], threading.Lock(), iter(enumerate(ev))

        def work():
            with httpx.Client(base_url=f"http://127.0.0.1:{8017 + cc}", trust_env=False) as c:
                while True:
                    with lk:
                        i, e = next(it, (None, None))
                    if e is None:
                        return
                    z = time.perf_counter()
                    r = c.post("/score", json=e)
                    r.raise_for_status()
                    if i >= warm:
                        l.append((time.perf_counter() - z) * 1e3)
                        late[0] += r.json()["late"]
        t = time.time()
        T = [threading.Thread(target=work) for _ in range(cc)]
        [x.start() for x in T]
        [x.join() for x in T]
        rows.append(dict(mode="HTTP /score（本机，单工作进程）", concurrency=cc, requests=len(l), throughput_rps=len(ev) / (time.time() - t), late_events=late[0], **q(l)))
        srv.should_exit = True
        th.join()
    if redis_url:
        from fraud_redis import RedisStore
        st = RedisStore(redis_url, prefix=f"replay{int(time.time())}:", ttl_sec=3600)
        hist = 5000
        sub = df.iloc[first - hist:first + warm + min(n, 1000)]
        a, ev = ready(st)
        b, ev2 = ready()
        l, same = [], 0
        for i, e in enumerate(ev):
            z = time.perf_counter()
            o = a.score(e)
            if i >= warm:
                l.append((time.perf_counter() - z) * 1e3)
            w = b.score(ev2[i])
            same += o["score"] == w["score"] and o["decision"] == w["decision"]
        rows.append(dict(mode="进程内 score()，Redis 存状态（预载 5000 笔）", concurrency=1, requests=len(l), throughput_rps=1000 / np.mean(l), identical_to_memory=f"{same}/{len(ev)}", **q(l)))
    R = pd.DataFrame(rows).assign(**env, peak_rss_mb=round(psutil.Process().memory_info().rss / 1e6))
    print(save_csv(R, "09_latency.csv").round(3).iloc[:, :12].to_string())


def trace(df, seg):
    """从交易到处置的追踪示例：测试期第一笔被送审的交易，带完整历史回放。"""
    w = pd.read_csv(OUT / "08_worked_example.csv").set_index("item").value
    i = int(np.flatnonzero(df.TransactionID.to_numpy() == int(float(w.TransactionID)))[0])
    uid, dev = make_keys(df)
    keep = ((uid == uid[i]) if uid[i] else pd.Series(False, index=df.index)) | (df.card1 == df.card1[i]) | ((dev == dev[i]) if dev[i] else False) | (df.P_emaildomain == df.P_emaildomain[i])
    eng = FraudEngine()
    for e in events(df[keep & (df.index < i)]):
        _, k = eng.fe.features(e)
        eng.fe.observe(e, k)
    e = next(events(df.iloc[[i]]))
    o = eng.score(e)
    o.pop("latency_ms"); o.pop("model_ms")
    json.dump(dict(说明="历史回放示例；TransactionID 来自公开数据集，不含个人信息", request={k: v for k, v in e.items() if v is not None}, history_events_used=int((keep & (df.index < i)).sum()), response=o, offline_score=float(np.load(CACHE / "pred_L1.npy")[i]), label_revealed_afterwards=int(df.isFraud[i])), open(OUT / "09_trace_example.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("追踪示例", o["score"], o["decision"], float(np.load(CACHE / "pred_L1.npy")[i]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", type=int, default=3000)
    ap.add_argument("--redis", default="")
    ap.add_argument("--part", default="all")
    a = ap.parse_args()
    df = load_raw()
    seg = split_time(df.TransactionDT)
    if a.part in ("all", "parity"):
        parity(df, seg)
        trace(df, seg)
    if a.part in ("all", "latency"):
        latency(df, seg, a.latency if not SMOKE else 300, a.redis)

