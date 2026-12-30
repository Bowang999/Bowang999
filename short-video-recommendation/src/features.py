# -*- coding: utf-8 -*-
"""历史快照特征。

唯一的时间规则：第 d 天的任何样本或候选，只能用日期 < d 的标准曝光记录。
所以同一天内的先后、同一毫秒的并列都不会泄漏（同日反馈一律不可见）。
"""
import numpy as np

DAY = 64  # 复合键 key*DAY+day


class Asof:
    """按 (key, day) 累计计数，支持查询“day 之前”的累计值。"""
    def __init__(self, key, day, *vals):
        comp = key.astype(np.int64) * DAY + day
        u, inv = np.unique(comp, return_inverse=True)
        self.comp = u
        cols = [np.bincount(inv, minlength=len(u))] + [np.bincount(inv, weights=v, minlength=len(u)) for v in vals]
        self.cum = np.cumsum(np.stack(cols, 1).astype(np.float64), 0)
        k = u // DAY
        self.first = np.searchsorted(k, k, side="left") if len(u) else np.zeros(0, int)
        base = np.vstack([np.zeros((1, self.cum.shape[1])), self.cum])[self.first] if len(u) else self.cum
        self.cum = (self.cum - base).astype(np.float32)

    def get(self, key, day, window=None):
        """返回 day 之前的累计 (n, 1+len(vals))；window=w 时只算 [day-w, day-1]。"""
        r = self._at(key, day)
        if window: r = r - self._at(key, np.maximum(np.asarray(day) - window, 0))
        return r

    def _at(self, key, day):
        key = np.asarray(key, dtype=np.int64)
        out = np.zeros((len(key), self.cum.shape[1]), np.float32)
        if len(self.comp) == 0: return out
        p = np.searchsorted(self.comp, key * DAY + day) - 1
        ok = (p >= 0); ok[ok] = self.comp[p[ok]] // DAY == key[ok]
        out[ok] = self.cum[p[ok]]
        return out


BASE = ["u_exp", "u_rate", "u_exp3", "u_rate3", "v_exp", "v_pos", "v_rate", "v_exp3", "a_exp", "a_rate", "t_rate",
        "ua_exp", "ua_pos", "ua_rate", "ut_exp", "ut_rate", "uv_exp", "dur_s", "is_ad", "age", "tag", "global_rate"]
CTX = ["tab", "hour"]


class Store:
    """用标准曝光日志建各维度累计表。D 为 data.load() 的字典（只传标准日志）。"""
    def __init__(self, u, v, day, y, V, n_user):
        self.V, self.nu = V, n_user
        self.na, self.nt = int(V["author"].max()) + 1, int(V["tag"].max()) + 1
        a, t = V["author"][v], V["tag"][v]
        self.U = Asof(u, day, y); self.I = Asof(v, day, y); self.A = Asof(a, day, y); self.T = Asof(t, day, y)
        self.UA = Asof(u.astype(np.int64) * self.na + a, day, y)
        self.UT = Asof(u.astype(np.int64) * self.nt + t, day, y)
        self.UV = Asof(u.astype(np.int64) * len(V["author"]) + v, day, y)
        self.G = Asof(np.zeros(len(u), np.int64), day, y)

    def base(self, u, v, day):
        u, v = np.asarray(u, np.int64), np.asarray(v, np.int64); day = np.broadcast_to(np.asarray(day), u.shape)
        a, t = self.V["author"][v], self.V["tag"][v]
        g = self.G.get(np.zeros(len(u), np.int64), day); g = np.where(g[:, 0] > 0, g[:, 1] / np.maximum(g[:, 0], 1), 0.5)
        sm = lambda c, k, pr: (c[:, 1] + k * pr) / (c[:, 0] + k)
        U, U3 = self.U.get(u, day), self.U.get(u, day, 3); ur = sm(U, 20, g)
        I, I3 = self.I.get(v, day), self.I.get(v, day, 3)
        A, T = self.A.get(a, day), self.T.get(t, day); ar, tr = sm(A, 20, g), sm(T, 50, g)
        UA, UT = self.UA.get(u * self.na + a, day), self.UT.get(u * self.nt + t, day)
        UV = self.UV.get(u * len(self.V["author"]) + v, day)
        age = day - self.V["upload"][v].astype(np.float32)
        age = np.where((self.V["upload"][v] < -9000) | (age < 0), -1, np.minimum(age, 400))
        X = np.stack([np.log1p(U[:, 0]), ur, np.log1p(U3[:, 0]), sm(U3, 20, ur), np.log1p(I[:, 0]), np.log1p(I[:, 1]),
                      sm(I, 10, ar), np.log1p(I3[:, 0]), np.log1p(A[:, 0]), ar, tr, np.log1p(UA[:, 0]),
                      np.log1p(UA[:, 1]), sm(UA, 5, ur), np.log1p(UT[:, 0]), sm(UT, 10, ur), UV[:, 0],
                      np.minimum(self.V["dur"][v] / 1000., 600), self.V["ad"][v], age, t, g], 1)
        return X.astype(np.float32)


def user_day_seq(u, v, day, y, n_user, days, L):
    """每个 (用户, 天) 的历史正反馈序列：日期 < day 的最近 L 条，最近的在最右，左侧补 0。
    输入必须已按时间排好序。返回 int32 [len(days), n_user, L]，视频编号整体 +1，0 表示空位。"""
    m = y > 0; u, v, day = u[m], v[m], day[m]
    o = np.argsort(u, kind="stable"); u, v, day = u[o], v[o], day[o]
    st = np.searchsorted(u, np.arange(n_user + 1))
    out = np.zeros((len(days), n_user, L), np.int32)
    for i in range(n_user):
        vi, di = v[st[i]:st[i + 1]], day[st[i]:st[i + 1]]   # 日期在用户内非降
        for k, d in enumerate(days):
            e = np.searchsorted(di, d); h = vi[max(0, e - L):e]
            if len(h): out[k, i, L - len(h):] = h + 1
    return out
