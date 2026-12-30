# -*- coding: utf-8 -*-
"""本机实时评分原型：特征、模型、策略与离线实验共用同一套代码。
启动（仅绑定本机）： python fraud_service.py --port 8008  [--redis redis://127.0.0.1:6379/0]
接口： GET /health   POST /score   POST /flush
这是历史数据回放用的原型，没有连接任何真实支付渠道。"""
import argparse
import threading
import time
from collections import OrderedDict

import numpy as np

from fraud_lib import *
from fraud_policy import ACT, Cost, decide_cost

VERSION = "fraud_v2-L1-1.0"
NAMES = {"u_n": "同一代理用户此前交易数", "u_amt_ratio": "金额 / 历史均值", "u_gap": "距上一笔秒数", "u_n_24h": "24 小时内笔数", "u_new_dev": "是否新设备", "d_n_uid": "设备此前关联的代理用户数", "c_n_uid": "同 card1 关联的代理用户数"}


class FraudEngine:
    def __init__(s, store=None, idem_size=200000):
        import lightgbm as lgb
        lock = json.load(open(OUT / "08_locked_policy.json", encoding="utf-8"))
        assert lock["model"] == "L1", "服务只实现了单模型主策略 L1"
        s.lock = lock
        s.meta = json.load(open(CACHE / "meta_L1.json"))
        s.model = lgb.Booster(model_file=str(CACHE / "model_L1.txt"))
        s.enc = Encoder(json.load(open(CACHE / "encoder.json", encoding="utf-8")))
        s.fe, s.cost = OnlineFeatures(store), Cost(CFG)
        s.done, s.idem = OrderedDict(), idem_size
        s.day, s.used = None, 0
        s.mu = threading.Lock()
        s.n = 0

    def row(s, e, hist):
        """按训练时的列顺序拼出一行特征。"""
        t, a = float(e["TransactionDT"]), float(np.float32(e["TransactionAmt"]))
        day = np.floor(t / 86400)
        v = dict(hist)
        v.update(hour=np.floor(t / 3600) % 24, weekday=day % 7, amt_log=np.log1p(a), amt_cents=np.round((a - np.floor(a)) * 100) / 100, TransactionAmt=a)
        for c in s.meta["cols"]:
            if c in v:
                continue
            if c in s.enc.maps:
                v[c] = s.enc.one(c, e.get(c))
            elif c.endswith("n") and c[:-1] in DN:
                v[c] = day - np.float32(np.nan if e.get(c[:-1]) is None else e[c[:-1]])
            else:
                x = e.get(c)
                v[c] = np.nan if x is None else x
        return np.array([[v[c] for c in s.meta["cols"]]], dtype="float32")

    def prob(s, raw):
        k = s.lock["calibration"]
        if k == "none":
            return raw
        if k == "isotonic":                                     # 与 sklearn 的线性插值预测一致
            return np.interp(raw, s.lock["iso_x"], s.lock["iso_y"])
        c, b = s.lock["platt"]
        r = np.clip(raw, 1e-7, 1 - 1e-7)
        return 1 / (1 + np.exp(-(c * np.log(r / (1 - r)) + b)))

    def score(s, e, explain=True):
        t0 = time.perf_counter()
        with s.mu:
            k = e["TransactionID"]
            if k in s.done:                                    # 幂等：同一交易重复请求返回第一次的结果，不再更新状态
                return dict(s.done[k], duplicate=True)
            t = int(e["TransactionDT"])
            if s.fe.now is not None and t < s.fe.now:          # 乱序：状态里已有更晚的事件，无法得到严格历史，转人审且不更新状态
                out = dict(TransactionID=k, score=None, probability=None, decision="review", reasons=[dict(type="late_event", text="交易时间早于当前水位，历史特征不可用，转人工")], version=VERSION, late=True)
            else:
                h, keys = s.fe.features(e)
                X = s.row(e, h)
                t1 = time.perf_counter()
                raw = float(s.model.predict(X, num_threads=1)[0])
                t2 = time.perf_counter()
                p = float(s.prob(raw))
                a = float(np.float32(e["TransactionAmt"]))
                act, alt = decide_cost(np.array([p]), np.array([a]), s.cost, s.lock["lam"])
                act, alt, why = int(act[0]), int(alt[0]), []
                d = t // 86400
                if d != s.day:
                    s.day, s.used = d, 0
                if act == 1:
                    if s.used >= s.lock["daily_review_cap"]:
                        act = alt
                        why.append(dict(type="capacity", text=f"当日人审名额 {s.lock['daily_review_cap']} 已用完，走备用动作 {ACT[alt]}"))
                    else:
                        s.used += 1
                E = s.cost.expected(p, a)
                why.append(dict(type="cost", text="期望成本：" + "，".join(f"{n} {x:.2f}" for n, x in zip(("放行", "人审", "拦截"), E))))
                if explain and act:                            # 只对被干预的交易给出贡献最大的特征（对数几率单位）
                    c = s.model.predict(X, pred_contrib=True, num_threads=1)[0][:-1]
                    for i in np.argsort(-c)[:3]:
                        f = s.meta["cols"][i]
                        why.append(dict(type="feature", feature=f, name=NAMES.get(f, f), value=None if X[0, i] != X[0, i] else float(X[0, i]), contribution=round(float(c[i]), 4)))
                if h["u_known"] == 0:
                    why.append(dict(type="degraded", text="addr1 或 D1 缺失，没有代理用户历史"))
                s.fe.observe(e, keys)
                out = dict(TransactionID=k, score=raw, probability=p, decision=ACT[act], reasons=why, version=VERSION, late=False, model_ms=round((t2 - t1) * 1e3, 3))
            s.n += 1
            out["latency_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            s.done[k] = out
            if len(s.done) > s.idem:
                s.done.popitem(last=False)
            return dict(out, duplicate=False)


def make_app(engine):
    from typing import Any, Dict
    from fastapi import FastAPI, HTTPException
    app = FastAPI(title="fraud replay prototype")

    @app.get("/health")
    def health():
        return dict(status="ok", version=VERSION, scored=engine.n, entities=engine.fe.store.size() if isinstance(engine.fe.store, MemoryStore) else None, watermark=engine.fe.now)

    @app.post("/score")
    def score(e: Dict[str, Any]):
        for c in ("TransactionID", "TransactionDT", "TransactionAmt", "card1"):
            if e.get(c) is None:
                raise HTTPException(422, f"缺少必填字段 {c}")
        if not isinstance(e["TransactionDT"], int) or e["TransactionDT"] < 0 or not float(e["TransactionAmt"]) > 0:
            raise HTTPException(422, "TransactionDT 必须是非负整数，金额必须为正")
        return engine.score(e)

    @app.post("/flush")
    def flush():
        with engine.mu:
            engine.fe.flush()
        return dict(status="ok")
    return app


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--redis", default="")
    a = ap.parse_args()
    store = None
    if a.redis:
        from fraud_redis import RedisStore
        store = RedisStore(a.redis)
    uvicorn.run(make_app(FraudEngine(store)), host="127.0.0.1", port=a.port, log_level="warning")
