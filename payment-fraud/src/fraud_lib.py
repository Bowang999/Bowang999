# -*- coding: utf-8 -*-
"""第 6–12 步的公共库：时间切分、严格历史特征（离线向量化 + 在线逐笔）、序列索引、指标。

时间规则只有一条：目标交易 t 的历史特征只使用时间戳严格小于 t 的事件，窗口为 [t-w, t)。
同一时间戳的交易互相看不到；离线与在线实现同一套定义，由 tests/ 与第 9 步核对。
uid = card1 + addr1 + (交易日 - D1) 只是代理标识，不是真实用户；addr1 或 D1 缺失时没有 uid，按冷启动处理。
"""
import json
import os
from bisect import bisect_left

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import CACHE_ROOT, RESULTS, ROOT, find_csv

CFG = json.load(open(ROOT / "configs" / "fraud_v2.json", encoding="utf-8"))
SMOKE = os.environ.get("FRAUD_SMOKE") == "1"
OUT = RESULTS / ("fraud_v2_smoke" if SMOKE else "fraud_v2")
CACHE = CACHE_ROOT / ("smoke" if SMOKE else "full")
for _d in (OUT, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
BASE = (["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "card3", "card4",
         "card5", "card6", "addr1", "addr2", "dist1", "P_emaildomain", "R_emaildomain"] + C_COLS + D_COLS + M_COLS)
ID_COLS = ["TransactionID", "DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"]
CAT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo", "id_30", "id_31",
       "id_33"] + M_COLS
DN = ["D2", "D3", "D4", "D10", "D11", "D15"]
RAW_NUM = (["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"] + C_COLS + D_COLS)
ROW_NUM = ["hour", "weekday", "amt_log", "amt_cents"]              # 只由当前交易自身算出
ANCHOR = [f"{c}n" for c in DN]                                     # 交易日 - D：当前交易自带的日期锚点
WIN = CFG["windows_sec"]
HIST = (["u_known", "u_n", "u_amt_mean", "u_amt_std", "u_amt_ratio", "u_gap", "u_last_ratio", "u_n_prod", "u_n_email",
         "u_n_dev", "u_new_dev", "u_new_email", "u_C1_mean", "u_C13_mean", "u_C14_mean"]
        + [f"u_{k}_{w}" for w in WIN for k in ("n", "amt")]
        + ["c_n", "c_gap", "c_n_uid", "c_amt_24h"] + [f"c_n_{w}" for w in WIN]
        + ["d_known", "d_n", "d_gap", "d_n_uid", "d_n_card1", "d_n_24h", "e_n_24h"])


# ------------------------------------------------------------------ LightGBM 模型文件
# Windows 上 LightGBM 自己读写文件时不认识中文路径，所以由 Python 读写文件内容。
def save_booster(m, path, num_iteration=None):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(m.model_to_string(num_iteration=num_iteration))


def load_booster(path):
    import lightgbm as lgb
    with open(path, encoding="utf-8") as f:
        return lgb.Booster(model_str=f.read())


# ------------------------------------------------------------------ 数据
def load_raw():
    f = CACHE / "raw.parquet"
    if f.exists():
        return pd.read_parquet(f)
    tr = find_csv("train_transaction.csv")
    df = pd.read_csv(tr, usecols=BASE, nrows=CFG["smoke_rows"] if SMOKE else None)
    idf = pd.read_csv(find_csv("train_identity.csv"))
    idf.columns = [c.replace("-", "_") for c in idf.columns]
    assert df.TransactionID.is_unique and idf.TransactionID.is_unique, "主键重复"
    n = len(df)
    df = df.merge(idf[ID_COLS].assign(has_identity=1), on="TransactionID", how="left", validate="1:1")
    assert len(df) == n, "左连接改变了行数"
    df["has_identity"] = df.has_identity.fillna(0).astype("int8")
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    df.to_parquet(f, index=False)
    return df


def split_time(t):
    """按时间切四段；边界落在并列时间戳中间时，把整个时间戳归到前一段。返回每行的段号 0/1/2/3。"""
    t = np.asarray(t)
    n = len(t)
    seg = np.zeros(n, dtype="int8")
    for f in CFG["split_fractions"]:
        seg += t > t[int(n * f) - 1]
    return seg


SEG = ["train", "valid", "calib", "test"]


def make_keys(df):
    day = np.floor(df.TransactionDT / 86400 - df.D1)
    ok = df.addr1.notna() & df.D1.notna()
    uid = (df.card1.astype(int).astype(str) + "_" + df.addr1.fillna(-1).astype(int).astype(str) + "_"
           + day.fillna(-99999).astype(int).astype(str)).where(ok, None)
    dev = (df.DeviceInfo.astype(str) + "|" + df.id_31.astype(str) + "|" + df.id_33.astype(str)).where(df.DeviceInfo.notna(), None)
    return uid, dev


def row_features(df):
    out = pd.DataFrame(index=df.index)
    t = df.TransactionDT.to_numpy(float)
    a = df.TransactionAmt.to_numpy(float)
    out["hour"] = np.floor(t / 3600) % 24
    out["weekday"] = np.floor(t / 86400) % 7
    out["amt_log"] = np.log1p(a)
    out["amt_cents"] = np.round((a - np.floor(a)) * 100) / 100
    for c in DN:
        out[f"{c}n"] = np.floor(t / 86400) - df[c].to_numpy(float)
    return out.astype("float32")


# ------------------------------------------------------------------ 离线：严格历史特征
class KeyIndex:
    """按 (key, t, id) 排好序的事件表；对每个事件给出“同 key 且时间严格更早”的位置区间 [start, hi)。"""

    def __init__(s, key, t):
        code = pd.factorize(pd.Series(key))[0].astype(np.int64)          # None -> -1
        s.t = np.asarray(t, dtype=np.int64)
        s.valid = code >= 0
        s.code = np.where(s.valid, code, code.max() + 1 + np.arange(len(code)))   # 没有 key 的事件互不关联
        s.k = s.code * 10 ** 9 + s.t
        s.order = np.argsort(s.k, kind="stable")                         # 输入已按 (t, id) 排好，稳定排序保持 id 顺序
        s.ks = s.k[s.order]
        s.start = np.searchsorted(s.ks, s.code * 10 ** 9, side="left")
        s.hi = np.searchsorted(s.ks, s.k, side="left")                   # 严格小于 t

    def lo(s, w):
        return np.maximum(np.searchsorted(s.ks, s.k - w, side="left"), s.start)

    def cum(s, x):
        return np.concatenate([[0.0], np.cumsum(np.asarray(x, float)[s.order])])

    def total(s, x, w=None):
        if w is None:                    # 全部历史：在实体内部累加。若用全局累加再相减，平方和会损失精度，与在线逐笔累加对不上
            v = pd.Series(np.asarray(x, float)[s.order]).groupby(s.code[s.order]).cumsum().to_numpy()
            return np.where(s.hi > s.start, v[np.maximum(s.hi - 1, 0)], 0.0)
        c = s.cum(x)
        return c[s.hi] - c[s.lo(w)]

    def count(s, w=None):
        return (s.hi - (s.start if w is None else s.lo(w))).astype(float)

    def last(s, x):
        p = s.hi - 1
        return np.where(s.hi > s.start, np.asarray(x, float)[s.order[np.maximum(p, 0)]], np.nan)

    def distinct(s, val):
        """严格更早的事件里，同 key 下出现过多少个不同的非空 val。"""
        v = pd.factorize(pd.Series(val))[0]
        d = pd.DataFrame({"c": s.code[s.order], "v": v[s.order]})
        first = (~d.duplicated()) & (d.v >= 0)
        c = np.concatenate([[0], np.cumsum(first.to_numpy())])
        return (c[s.hi] - c[s.start]).astype(float)

    def seen_pair(s, val):
        """(key, val) 是否在严格更早的时间出现过；val 或 key 缺失时为 NaN。"""
        v = pd.factorize(pd.Series(val))[0]
        g = pd.DataFrame({"c": s.code, "v": v, "t": s.t})
        first = g.groupby(["c", "v"]).t.transform("min").to_numpy()
        return np.where((v >= 0) & s.valid, (first < s.t).astype(float), np.nan)

    def seq(s, K):
        """最近 K 个严格更早事件的行号，右对齐，-1 为补位。"""
        pos = s.hi[:, None] - np.arange(K, 0, -1)[None, :]
        return np.where(pos >= s.start[:, None], s.order[np.maximum(pos, 0)], -1).astype(np.int32)


def hist_features(df, uid, dev):
    t = df.TransactionDT.to_numpy(np.int64)
    a = df.TransactionAmt.to_numpy(float)
    U, Cd, D, E = KeyIndex(uid, t), KeyIndex(df.card1, t), KeyIndex(dev, t), KeyIndex(df.P_emaildomain.where(df.P_emaildomain.notna(), None), t)
    f = {}
    n = U.count()
    f["u_known"] = U.valid.astype(float)
    f["u_n"] = n
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, U.total(a) / n, np.nan)
        f["u_amt_mean"] = mean
        f["u_amt_std"] = np.sqrt(np.maximum(np.where(n > 0, U.total(a * a) / n, np.nan) - mean ** 2, 0))
        f["u_amt_ratio"] = a / mean
        f["u_gap"] = t - U.last(t)
        f["u_last_ratio"] = a / U.last(a)
        for c in ("C1", "C13", "C14"):
            f[f"u_{c}_mean"] = np.where(n > 0, U.total(df[c].fillna(0)) / n, np.nan)
    f["u_n_prod"] = U.distinct(df.ProductCD)
    f["u_n_email"] = U.distinct(df.P_emaildomain)
    f["u_n_dev"] = U.distinct(dev)
    f["u_new_dev"] = np.where(n > 0, 1 - U.seen_pair(dev), np.nan)
    f["u_new_email"] = np.where(n > 0, 1 - U.seen_pair(df.P_emaildomain), np.nan)
    for w, sec in WIN.items():
        f[f"u_n_{w}"] = U.count(sec)
        f[f"u_amt_{w}"] = U.total(a, sec)
        f[f"c_n_{w}"] = Cd.count(sec)
    f["c_n"] = Cd.count()
    f["c_gap"] = t - Cd.last(t)
    f["c_n_uid"] = Cd.distinct(uid)
    f["c_amt_24h"] = Cd.total(a, WIN["24h"])
    dk = D.valid
    f["d_known"] = dk.astype(float)
    f["d_n"] = np.where(dk, D.count(), np.nan)
    f["d_gap"] = np.where(dk, t - D.last(t), np.nan)
    f["d_n_uid"] = np.where(dk, D.distinct(uid), np.nan)
    f["d_n_card1"] = np.where(dk, D.distinct(df.card1), np.nan)
    f["d_n_24h"] = np.where(dk, D.count(WIN["24h"]), np.nan)
    f["e_n_24h"] = np.where(E.valid, E.count(WIN["24h"]), np.nan)
    return pd.DataFrame({k: np.asarray(f[k], dtype="float32") for k in HIST}, index=df.index), U


# ------------------------------------------------------------------ 类别编码：只在训练期拟合
class Encoder:
    """训练期出现次数 >= min_count 的类别得到 1..m；训练期少见或从未出现 -> 0；缺失 -> -1。"""

    def __init__(s, maps=None):
        s.maps = maps or {}

    def fit(s, df, min_count=None):
        m = min_count or CFG["min_category_count"]
        for c in CAT:
            v = df[c].dropna().astype(str).value_counts()
            s.maps[c] = {k: i + 1 for i, k in enumerate(sorted(v[v >= m].index))}
        return s

    def one(s, c, v):
        if v is None or v != v:
            return -1
        return s.maps[c].get(str(v), 0)

    def transform(s, df):
        out = {}
        for c in CAT:
            x = df[c]
            r = x.astype(str).map(s.maps[c]).fillna(0).astype("int32").to_numpy()
            out[c] = np.where(x.isna(), -1, r).astype("int32")
        return pd.DataFrame(out, index=df.index)


# ------------------------------------------------------------------ 在线：逐笔状态
def _f(x):
    return float("nan") if x is None else float(x)


class MemoryStore:
    """状态存储接口：get/set 一个实体的状态字典。Redis 版本见 fraud_redis.py，接口相同。"""

    def __init__(s):
        s.d = {}

    def get(s, k):
        return s.d.get(k)

    def set(s, k, v):
        s.d[k] = v

    def size(s):
        return len(s.d)


def _new(kind):
    b = {"n": 0, "last_t": None, "ev": []}          # ev: [(t, amt)]，只保留 7 天窗口内的事件
    if kind == "u":
        b.update(sa=0.0, sa2=0.0, c1=0.0, c13=0.0, c14=0.0, last_a=None, prod=[], email=[], dev=[], seq=[])
    if kind == "c":
        b.update(uid={})
    if kind == "d":
        b.update(uid={}, card={})
    return b


class OnlineFeatures:
    """逐笔计算与 hist_features 相同的特征。
    同一时间戳：先全部打分，等到更晚的事件到来（或显式 flush）才写入状态。"""

    def __init__(s, store=None, max_seq=20):
        s.store = store or MemoryStore()
        s.pending = []
        s.now = None
        s.max_seq = max_seq

    @staticmethod
    def keys(e):
        t, d1, ad = e["TransactionDT"], _f(e.get("D1")), _f(e.get("addr1"))
        uid = None if d1 != d1 or ad != ad else f"{int(e['card1'])}_{int(ad)}_{int(np.floor(t / 86400 - np.float32(d1)))}"
        di = e.get("DeviceInfo")
        dev = None if di is None or di != di else f"{di}|{e.get('id_31')}|{e.get('id_33')}"
        em = e.get("P_emaildomain")
        return uid, dev, None if em is None or em != em else em

    def features(s, e):
        """要求 e 的时间 >= 当前水位；更早的事件由调用方按乱序处理。"""
        t, a = int(e["TransactionDT"]), float(np.float32(e["TransactionAmt"]))
        if s.now is not None and t > s.now:
            s.flush()
        uid, dev, em = s.keys(e)
        nan = float("nan")
        f = dict.fromkeys(HIST, nan)

        def win(st, w):
            i = bisect_left(st["ev"], (t - w,))
            return st["ev"][i:]

        u = (s.store.get("u:" + uid) if uid else None) or _new("u")
        f["u_known"] = float(uid is not None)
        n = u["n"]
        f["u_n"] = n
        for k, L in (("u_n_prod", "prod"), ("u_n_email", "email"), ("u_n_dev", "dev")):
            f[k] = len(u[L])
        if n:
            m = u["sa"] / n
            f["u_amt_mean"], f["u_amt_std"] = m, max(u["sa2"] / n - m * m, 0.0) ** 0.5
            f["u_amt_ratio"] = a / m if m else nan
            f["u_gap"], f["u_last_ratio"] = t - u["last_t"], a / u["last_a"] if u["last_a"] else nan
            f["u_C1_mean"], f["u_C13_mean"], f["u_C14_mean"] = u["c1"] / n, u["c13"] / n, u["c14"] / n
            if dev is not None:
                f["u_new_dev"] = float(dev not in u["dev"])
            if em is not None:
                f["u_new_email"] = float(em not in u["email"])
        c = s.store.get(f"c:{int(e['card1'])}") or _new("c")
        for w, sec in WIN.items():
            x = win(u, sec)
            f[f"u_n_{w}"], f[f"u_amt_{w}"] = len(x), sum(v[1] for v in x)
            x = win(c, sec)
            f[f"c_n_{w}"] = len(x)
            if w == "24h":
                f["c_amt_24h"] = sum(v[1] for v in x)
        f["c_n"], f["c_n_uid"] = c["n"], len(c["uid"])
        if c["n"]:
            f["c_gap"] = t - c["last_t"]
        f["d_known"] = float(dev is not None)
        if dev is not None:
            d = s.store.get("d:" + dev) or _new("d")
            f["d_n"], f["d_n_uid"], f["d_n_card1"], f["d_n_24h"] = d["n"], len(d["uid"]), len(d["card"]), len(win(d, WIN["24h"]))
            if d["n"]:
                f["d_gap"] = t - d["last_t"]
        if em is not None:
            m_ = s.store.get("e:" + em) or _new("e")
            f["e_n_24h"] = len(win(m_, WIN["24h"]))
        return f, (uid, dev, em)

    def observe(s, e, keys):
        """登记事件，但先放进待写队列；同一时间戳的其他事件看不到它。"""
        t = int(e["TransactionDT"])
        if s.now is None or t >= s.now:
            s.now = t
            s.pending.append((e, keys))

    def flush(s):
        for e, (uid, dev, em) in sorted(s.pending, key=lambda x: x[0]["TransactionID"]):
            t, a = int(e["TransactionDT"]), float(np.float32(e["TransactionAmt"]))
            z = lambda c: 0.0 if _f(e.get(c)) != _f(e.get(c)) else _f(e.get(c))
            for kind, key in (("u", uid), ("c", str(int(e["card1"]))), ("d", dev), ("e", em)):
                if key is None:
                    continue
                st = s.store.get(f"{kind}:{key}") or _new(kind)
                st["n"] += 1
                st["last_t"] = t
                st["ev"].append((t, a))
                cut = bisect_left(st["ev"], (t - (WIN["7d"] if kind in "uc" else WIN["24h"]),))
                if cut:
                    del st["ev"][:cut]                  # 过期事件移出窗口；累计计数保留
                if kind == "u":
                    st["sa"] += a
                    st["sa2"] += a * a
                    st["c1"] += z("C1"); st["c13"] += z("C13"); st["c14"] += z("C14")
                    st["last_a"] = a
                    for L, v in (("prod", e.get("ProductCD")), ("email", em), ("dev", dev)):
                        if v is not None and v == v and v not in st[L]:
                            st[L].append(v)
                if kind in "cd" and uid is not None:
                    st["uid"][uid] = 1
                if kind == "d":
                    st["card"][str(int(e["card1"]))] = 1
                s.store.set(f"{kind}:{key}", st)
        s.pending = []


# ------------------------------------------------------------------ 指标
def ks(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    o = np.argsort(-p, kind="stable")
    y, p = y[o], p[o]
    last = np.r_[p[1:] != p[:-1], True]
    return float(np.max(np.abs(np.cumsum(y)[last] / y.sum() - np.cumsum(1 - y)[last] / (1 - y).sum())))


def topk(y, p, amt, rate):
    """审核分数最高的 rate 比例。边界同分时按期望计：同分组内随机抽取的期望值，避免行号顺序影响结果。"""
    y, p, amt = np.asarray(y, float), np.asarray(p, float), np.asarray(amt, float)
    k = max(1, int(round(len(y) * rate)))
    th = np.partition(p, -k)[-k]
    hi, eq = p > th, p == th
    w = hi + eq * ((k - hi.sum()) / eq.sum())
    tp = (w * y).sum()
    return dict(k=k, precision=tp / k, recall=tp / y.sum(), amount_recall=(w * y * amt).sum() / (y * amt).sum(),
                false_alarm_rate=(w * (1 - y)).sum() / (1 - y).sum(), ties_at_cutoff=int(eq.sum()))


def report(y, p, amt):
    """AP = sklearn average_precision_score：Σ(R_n - R_{n-1})·P_n，阶梯求和，不做线性插值。"""
    r = dict(n=int(len(y)), fraud=int(np.sum(y)), ap=float(average_precision_score(y, p)), auc=float(roc_auc_score(y, p)), ks=ks(y, p))
    for q in CFG["topk_rates"]:
        z = topk(y, p, amt, q)
        r.update({f"p@{q:.0%}": z["precision"], f"r@{q:.0%}": z["recall"], f"amt_r@{q:.0%}": z["amount_recall"], f"fpr@{q:.0%}": z["false_alarm_rate"]})
    return r


def day_bootstrap(y, a, b, day, n=300, seed=42):
    """配对按天自助：抽天，不抽单笔；返回 AP(a)-AP(b) 的点估计与 95% 区间，以及 a 更好的天数。"""
    y, a, b, day = map(np.asarray, (y, a, b, day))
    U = np.unique(day)
    ix = [np.flatnonzero(day == d) for d in U]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
        d.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    w = sum(average_precision_score(y[i], a[i]) > average_precision_score(y[i], b[i]) for i in ix if 0 < y[i].sum() < len(i))
    return dict(delta_ap=average_precision_score(y, a) - average_precision_score(y, b), lo95=float(np.quantile(d, .025)), hi95=float(np.quantile(d, .975)), days_better=int(w), days=len(U))


def save_csv(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    return df
