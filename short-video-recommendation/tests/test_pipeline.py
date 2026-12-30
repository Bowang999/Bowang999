# -*- coding: utf-8 -*-
import numpy as np, pytest, torch
from features import Asof, Store, user_day_seq
import recall as rc, rerank as rr


def world(seed=0, n=3000, nu=12, nv=80, days=10):
    g = np.random.default_rng(seed); day = np.sort(g.integers(0, days, n)); S = dict(u=g.integers(0, nu, n).astype(np.int32), v=g.integers(0, nv, n).astype(np.int32), day=day.astype(np.int8), y=g.integers(0, 2, n).astype(np.int8))
    V = dict(author=g.integers(0, 15, nv).astype(np.int32), tag=g.integers(0, 6, nv).astype(np.int32), upload=g.integers(-5, 3, nv), dur=np.full(nv, 9000.), ad=np.zeros(nv, np.int8), vid=np.arange(nv)); return S, V, nu


def corrupt(S, d, seed=9):
    """把第 d 天及以后的交互全部改掉，并追加新的未来交互。"""
    g = np.random.default_rng(seed); T = {k: v.copy() for k, v in S.items()}; m = T["day"] >= d; T["y"][m] = 1 - T["y"][m]; T["v"][m] = g.integers(0, 80, m.sum())
    e = 500; return {"u": np.r_[T["u"], g.integers(0, 12, e)].astype(np.int32), "v": np.r_[T["v"], g.integers(0, 80, e)].astype(np.int32), "day": np.r_[T["day"], np.full(e, 9)].astype(np.int8), "y": np.r_[T["y"], np.ones(e)].astype(np.int8)}


def test_asof_matches_bruteforce():
    S, V, nu = world(); A = Asof(S["u"], S["day"], S["y"]); q = np.repeat(np.arange(nu), 11); d = np.tile(np.arange(11), nu)
    for w in (None, 3):
        g = A.get(q, d, w)
        for i in range(len(q)):
            m = (S["u"] == q[i]) & (S["day"] < d[i]) & ((S["day"] >= d[i] - w) if w else True); assert g[i].tolist() == [m.sum(), S["y"][m].sum()]


@pytest.mark.parametrize("d", [1, 5, 8])
def test_future_and_same_day_cannot_change_features(d):
    S, V, nu = world(); T = corrupt(S, d); u, v = np.repeat(np.arange(nu), 80), np.tile(np.arange(80), nu)
    a, b = (Store(x["u"], x["v"], x["day"], x["y"], V, nu).base(u, v, np.full(len(u), d)) for x in (S, T)); assert np.array_equal(a, b)
    assert np.array_equal(user_day_seq(S["u"], S["v"], S["day"], S["y"], nu, [d], 20), user_day_seq(T["u"], T["v"], T["day"], T["y"], nu, [d], 20))


def test_future_cannot_change_lists():
    S, V, nu = world(); T = corrupt(S, 6); us = np.arange(nu); a, b = rc.Hist(S, V, nu, 6), rc.Hist(T, V, nu, 6)
    for f in (lambda H: rc.popular(H, us, 10, 3), lambda H: rc.itemcf(H, us, 10, .5, 3.), lambda H: rc.author_route(H, us, 10, 3.)): assert np.array_equal(f(a)[0], f(b)[0])


def test_itemcf_equals_bruteforce_pairs():
    S, V, nu = world(n=250); H = rc.Hist(S, V, nu, 7); al, hl = .5, 3.; like = {u: {} for u in range(nu)}
    for u, v, d in zip(H.pu, H.pv, H.pd): like[u][v] = d
    n = np.bincount(H.pv, minlength=80); A, B = rc.itemcf(H, np.arange(nu), 80, al, hl, 200, 2); seen = set(H.seen.tolist())
    for u in range(nu):
        sc = {}
        for j in range(80):
            if n[j] < 2 or u * 80 + j in seen: continue
            s = sum(.5 ** ((6 - d) / hl) * sum(1 / np.log1p(len(like[w])) for w in range(nu) if i in like[w] and j in like[w]) / (n[i] * n[j]) ** al for i, d in like[u].items() if n[i] >= 2)
            if s > 0: sc[j] = s
        got = dict(zip(A[u][A[u] >= 0], B[u][A[u] >= 0])); assert set(got) == set(sc)
        for j in sc: assert got[j] == pytest.approx(sc[j], rel=1e-4)


def test_itemcf_hand_example():
    # 甲喜欢 0、1；乙喜欢 0、1、2；丙喜欢 0。给丙推荐：1 被甲乙共现，2 只被乙共现
    V = dict(author=np.zeros(3, int), tag=np.zeros(3, int), upload=np.zeros(3), dur=np.zeros(3), ad=np.zeros(3)); S = dict(u=np.array([0, 0, 1, 1, 1, 2]), v=np.array([0, 1, 0, 1, 2, 0]), day=np.zeros(6, int), y=np.ones(6, int))
    H = rc.Hist(S, V, 3, 1); A, B = rc.itemcf(H, np.array([2]), 2, .5, 1000., 200, 1); assert A[0].tolist() == [1, 2]
    assert B[0][0] == pytest.approx((1 / np.log(3) + 1 / np.log(4)) / np.sqrt(3 * 2), rel=1e-4); assert B[0][1] == pytest.approx(1 / np.log(4) / np.sqrt(3), rel=1e-4)


def test_seen_filtered_and_no_dup():
    S, V, nu = world(n=300); H = rc.Hist(S, V, nu, 6); us = np.arange(nu)
    for f in (rc.popular(H, us, 30, 7)[0], rc.itemcf(H, us, 30, .5, 3.)[0], rc.author_route(H, us, 30, 3.)[0]):
        for u in us: x = f[u][f[u] >= 0]; assert len(set(x)) == len(x) and not H.is_seen(np.full(len(x), u), x).any()


def test_new_user_and_empty_history():
    S, V, nu = world(n=300); H = rc.Hist(S, V, nu + 1, 6); assert (rc.itemcf(H, np.array([nu]), 5, .5, 3.)[0] < 0).all() and (rc.author_route(H, np.array([nu]), 5, 3.)[0] < 0).all() and (rc.popular(H, np.array([nu]), 5, 3)[0] >= 0).all()
    E = rc.Hist(S, V, nu, 0); assert len(E.pool) == 0 and (rc.popular(E, np.arange(nu), 5, 3)[0] < 0).all() and np.isfinite(Store(S["u"], S["v"], S["day"], S["y"], V, nu).base([0], [0], 0)).all()


def test_ties_are_deterministic():
    ids, _ = rc.topn(np.array([5, 3, 9, 1]), np.array([1., 1., 2., 1.]), 3); assert ids.tolist() == [9, 1, 3]


def test_din_padding_and_empty_history():
    from s03_rank import DIN
    torch.manual_seed(0); net = DIN((10, 5, 5), 3, 4, "din"); q, h = torch.randn(2, 12), torch.randn(2, 6, 12); m = torch.tensor([[0, 0, 0, 1, 1, 1.], [0, 0, 0, 0, 0, 0]]); a = net.pool(q, h, m); h2 = h.clone(); h2[0, :3] = 99
    assert torch.allclose(a, net.pool(q, h2, m)) and torch.all(a[1] == 0) and torch.allclose(a[0], net.pool(q[:1], h[:1, 3:], m[:1, 3:])[0], atol=1e-6)


def test_author_cap_mmr():
    au, tg = np.array([0, 0, 0, 1, 2]), np.array([1, 1, 1, 1, 2]); ids = np.arange(5); s = np.array([.9, .8, .7, .6, .5]); L, w = rr.author_cap(ids, s, au, 3, 1); assert L.tolist() == [0, 3, 4] and set(w) == {1, 2}
    assert rr.author_cap(ids, s, au, 5, 1)[0].tolist() == [0, 3, 4, 1, 2]; assert rr.mmr(ids, s, au, tg, 3, 1.0).tolist() == [0, 1, 2] and rr.mmr(ids, s, au, tg, 3, .3).tolist()[:2] == [0, 4]
    assert len(rr.author_cap(ids[:0], s[:0], au, 3, 1)[0]) == 0 and rr.diversity(L, au, tg)["作者数"] == 3


def test_target_excludes_seen_same_as_recall():
    S = dict(u=np.array([0, 0, 0]), v=np.array([1, 1, 2]), day=np.array([0, 1, 1]), y=np.array([1, 1, 1])); V = dict(author=np.zeros(3, int)); H = rc.Hist(S, V, 1, 1); T = rc.Targets(S, H, 1, np.array([0])); assert T.n.tolist() == [1] and T.raw_n.tolist() == [2] and T.n_cov.tolist() == [0]
