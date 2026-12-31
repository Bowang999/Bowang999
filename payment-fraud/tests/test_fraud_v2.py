# -*- coding: utf-8 -*-
"""回归测试： python -m pytest -q tests
特征与策略测试只用合成事件；标 needs_model 的测试在没有训练产物时跳过；Redis 测试在没有设置 FRAUD_TEST_REDIS 时跳过。"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fraud_lib as F
from fraud_policy import Cost, apply_capacity, decide_cost, outcome

needs_model = pytest.mark.skipif(not (F.CACHE / "model_L1.txt").exists() or not (F.OUT / "08_locked_policy.json").exists(), reason="先运行第 7、8 步")


def ev(i, t, amt=50.0, card=1000, addr=100.0, d1=0.0, dev="A", email="x.com", prod="W", **k):
    e = dict(TransactionID=i, TransactionDT=t, TransactionAmt=amt, card1=card, addr1=addr, D1=d1, DeviceInfo=dev, id_31="chrome", id_33=None, P_emaildomain=email, ProductCD=prod, C1=1.0, C13=2.0, C14=None)
    e.update(k)
    return e


def frame(evs):
    d = pd.DataFrame(evs)
    for c in F.BASE + F.ID_COLS:
        if c not in d:
            d[c] = np.nan
    d = d.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    for c in ("TransactionAmt", "D1", "addr1", "C1", "C13", "C14"):
        d[c] = d[c].astype("float32")
    for c in ("DeviceInfo", "id_31", "id_33", "P_emaildomain", "ProductCD"):
        d[c] = d[c].astype(object).where(d[c].notna(), None)
    return d


def offline(evs):
    d = frame(evs)
    return F.hist_features(d, *F.make_keys(d))[0].set_index(d.TransactionID)


def online(evs):
    o, r = F.OnlineFeatures(), {}
    for e in evs:
        h, k = o.features(e)
        o.observe(e, k)
        r[e["TransactionID"]] = h
    return pd.DataFrame(r).T[F.HIST].astype("float32")


def random_events(n=400, seed=0):
    r = np.random.default_rng(seed)
    t = np.sort(r.integers(86400 * 5, 86400 * 5 + 40000 * 20, n) // 500 * 500)          # 故意制造大量并列时间戳
    return [ev(i, int(t[i]), float(r.integers(1, 200)), int(r.integers(1, 6)), None if r.random() < .1 else float(r.integers(1, 3)), None if r.random() < .05 else float(t[i] // 86400), None if r.random() < .5 else str(r.integers(1, 4)), None if r.random() < .2 else str(r.integers(1, 3)), str(r.integers(1, 3))) for i in range(n)]


def test_locations_can_be_set(tmp_path):
    """数据、缓存、结果的位置可以用环境变量指定；没有数据时报错要说清楚去哪里找。"""
    import subprocess
    e = dict(os.environ, FRAUD_DATA_DIR=str(tmp_path / "数据"), FRAUD_CACHE_DIR=str(tmp_path / "缓存"), FRAUD_RESULTS_DIR=str(tmp_path / "结果"), PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    code = "import fraud_lib as F; print(F.CACHE); print(F.OUT); F.load_raw()"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", env=e, capture_output=True, text=True, encoding="utf-8")
    assert str(tmp_path / "缓存") in r.stdout and str(tmp_path / "结果") in r.stdout
    assert r.returncode != 0 and "FRAUD_DATA_DIR" in r.stderr and str(tmp_path / "数据") in r.stderr


def test_booster_roundtrip_in_chinese_path(tmp_path):
    """模型写进中文路径再读回来，预测逐位相同（Windows 上 LightGBM 自己读写中文路径会失败）。"""
    import lightgbm as lgb
    r = np.random.default_rng(0)
    x = r.normal(size=(500, 4))
    y = (x[:, 0] + r.normal(size=500) > 0).astype(int)
    m = lgb.train(dict(objective="binary", verbose=-1, num_threads=1), lgb.Dataset(x, y), 10)
    f = tmp_path / "模型文件"
    f.mkdir()
    F.save_booster(m, f / "模型.txt", 7)
    assert np.array_equal(F.load_booster(f / "模型.txt").predict(x), m.predict(x, num_iteration=7))


def test_online_equals_offline_with_ties_and_missing():
    E = random_events()
    a, b = online(E), offline(E)
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_names=False, rtol=1e-5, atol=1e-3)


def test_tie_order_does_not_matter():
    E = random_events(seed=1)
    r = np.random.default_rng(0)
    G = {}
    for e in E:
        G.setdefault(e["TransactionDT"], []).append(e)
    S = [x for t in sorted(G) for x in r.permutation(np.array(G[t], dtype=object))]
    pd.testing.assert_frame_equal(online(E).sort_index(), online(S).sort_index(), rtol=1e-6, atol=1e-3)


def test_same_timestamp_cannot_see_each_other():
    f = offline([ev(1, 900000), ev(2, 900000), ev(3, 900001)])
    assert f.u_n[1] == 0 and f.u_n[2] == 0 and f.u_n[3] == 2


def test_window_boundaries():
    t = 10 * 86400                                      # [t-w, t)：恰好 1 小时前算在内，再早 1 秒不算；当前时刻不算
    D = lambda x: float(x // 86400)                     # 保持同一个代理用户（开卡日 0）
    f = offline([ev(1, t - 3601, d1=D(t - 3601)), ev(2, t - 3600, d1=D(t - 3600)), ev(3, t - 1, d1=D(t - 1)), ev(4, t, 70.0, d1=D(t))])
    assert f.u_n_1h[4] == 2 and f.u_amt_1h[4] == 100 and f.u_n_24h[4] == 3 and f.u_n[4] == 3


def test_no_history_and_missing_identity_degrade():
    f = offline([ev(1, 900000, addr=None, dev=None), ev(2, 900100, addr=None, dev=None)])
    assert (f.u_known == 0).all() and f.u_n[2] == 0 and np.isnan(f.u_amt_mean[2]) and np.isnan(f.d_n[2]) and f.c_n[2] == 1


def test_future_append_keeps_past_features():
    E = random_events(seed=2)
    a = offline(E)
    b = offline(E + [ev(10000 + i, 86400 * 60 + i, 999.0, 1, 1.0, float((86400 * 60) // 86400 - 5)) for i in range(50)])
    pd.testing.assert_frame_equal(a, b.loc[a.index])


def test_labels_never_used_by_features():
    E = random_events(seed=3)
    a, b = offline([dict(e, isFraud=0) for e in E]), offline([dict(e, isFraud=1) for e in E])
    pd.testing.assert_frame_equal(a, b)


def test_state_expiry_keeps_counters():
    o = F.OnlineFeatures()
    for i, t in enumerate((10 * 86400, 11 * 86400, 30 * 86400)):
        h, k = o.features(ev(i, t, d1=float(t // 86400)))
        o.observe(ev(i, t, d1=float(t // 86400)), k)
    o.flush()
    s = o.store.get("c:1000")
    assert s["n"] == 3 and len(s["ev"]) == 1            # 7 天窗口外的明细被清掉，累计计数保留


def test_split_keeps_ties_together():
    t = np.repeat(np.arange(100), 7)
    s = F.split_time(t)
    assert pd.Series(s).groupby(t).nunique().max() == 1 and set(s) == {0, 1, 2, 3} and (np.diff(s) >= 0).all()


def test_encoder_unknown_and_missing():
    d = frame([ev(i, 900000 + i, email="a" if i < 5 else "b") for i in range(6)])
    e = F.Encoder().fit(d, min_count=3)
    assert e.one("P_emaildomain", "a") == 1 and e.one("P_emaildomain", "b") == 0 and e.one("P_emaildomain", "新") == 0 and e.one("P_emaildomain", None) == -1 and e.one("P_emaildomain", float("nan")) == -1


def test_topk_ties_expected_value():
    r = F.topk([1, 0, 0, 0], [.5] * 4, [1] * 4, .5)
    assert r["precision"] == pytest.approx(.25) and r["recall"] == pytest.approx(.5) and r["ties_at_cutoff"] == 4


def test_cost_by_hand():
    c = Cost(F.CFG)
    E = c.expected(.1, 100.0)                           # 放行 .1*115；人审 3+.1*.1*115+.9*.03*13；拦截 .9*13
    assert np.allclose(E, [11.5, 3 + 1.15 + .351, 11.7])
    a, alt = decide_cost(np.array([.1]), np.array([100.0]), c, 0.)
    assert a[0] == 1 and alt[0] == 0


def test_queue_cap_uses_only_arrival_order():
    p, fb, d = np.array([1, 1, 1, 0, 1]), np.array([0, 2, 2, 0, 2]), np.array([1, 1, 1, 1, 2])
    assert list(apply_capacity(p, fb, d, 2)) == [1, 1, 2, 0, 1] and list(apply_capacity(p, fb, d, 0)) == [0, 2, 2, 0, 2]


def test_review_is_not_equal_to_stopped():
    c = Cost(F.CFG)
    r, _ = outcome(np.array([1, 1]), [1, 0], [10., 10.], c)
    assert r["fraud_sent_to_action"] == 1 and r["fraud_stopped"] == pytest.approx(.9)


@needs_model
def test_engine_idempotent_late_and_cap():
    from fraud_service import FraudEngine
    g = FraudEngine()
    a = g.score(ev(1, 9000000))
    n = len(g.fe.pending)
    b = g.score(ev(1, 9000000))
    assert b["duplicate"] and b["score"] == a["score"] and len(g.fe.pending) == n
    g.score(ev(2, 9000100))
    c = g.score(ev(3, 9000050))
    assert c["late"] and c["decision"] == "review" and c["score"] is None
    g.lock = dict(g.lock, lam=-1e9, daily_review_cap=1)
    x = [g.score(ev(10 + i, 9000200 + i)) for i in range(3)]
    assert x[0]["decision"] == "review" and all(z["decision"] != "review" and any(r["type"] == "capacity" for r in z["reasons"]) for z in x[1:])


@needs_model
def test_api():
    from fastapi.testclient import TestClient
    from fraud_service import FraudEngine, make_app
    c = TestClient(make_app(FraudEngine()))
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/score", json=ev(1, 9000000)).json()
    assert {"score", "decision", "reasons", "version", "latency_ms"} <= set(r)
    assert c.post("/score", json=dict(TransactionID=5)).status_code == 422 and c.post("/score", json=ev(6, 9000001, -5.0)).status_code == 422


@needs_model
def test_full_replay_matches_offline():
    f = F.OUT / "09_parity_summary.csv"
    if not f.exists():
        pytest.skip("先运行第 9 步")
    s = pd.read_csv(f).set_index("item").value.astype(float)
    assert s.max_abs_score_diff < 1e-6 and s.decision_mismatch == 0


@pytest.mark.skipif(not os.environ.get("FRAUD_TEST_REDIS"), reason="设置 FRAUD_TEST_REDIS=redis://127.0.0.1:6379/0 后运行")
def test_redis_store_same_as_memory():
    import time
    from fraud_redis import RedisStore
    a, b = F.OnlineFeatures(RedisStore(os.environ["FRAUD_TEST_REDIS"], f"t{time.time()}:", 60)), F.OnlineFeatures()
    for e in random_events(200, 5):
        x, k = a.features(e)
        y, _ = b.features(e)
        assert all((x[c] == y[c]) or (x[c] != x[c] and y[c] != y[c]) for c in F.HIST)
        a.observe(e, k); b.observe(e, k)


def test_redis_refuses_remote_host():
    from fraud_redis import RedisStore
    with pytest.raises(ValueError):
        RedisStore("redis://example.com:6379/0")
