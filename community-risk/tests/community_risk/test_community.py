# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np, pytest, scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/community_risk"))
import cm_lib as L


def toy():
    # 0-1-2 同用户；3 只有自己；0-3 同商家同月；2-4 同商家同星级
    def g(e): r, c = zip(*(e + [(b, a) for a, b in e])); return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(5, 5))
    return np.array([[1.], [3.], [5.], [7.], [9.]], np.float32), {"rur": g([(0, 1), (1, 2), (0, 2)]), "rsr": g([(2, 4)]), "rtr": g([(0, 3)])}


def test_degree_and_neighbor_mean_by_hand():
    X, A = toy(); m, d = L.nbr_mean(A["rur"], X); assert d.tolist() == [2, 2, 2, 0, 0] and m[:3, 0].tolist() == [4, 3, 2]
    F, n = L.rel_features(X, A); i = {k: j for j, k in enumerate(n)}; assert F[0, i["rur_偏离0"]] == 1 - 4 and np.isnan(F[3, i["rur_均值0"]]) and F[3, i["rur_度"]] == 0 and F[4, i["rsr_均值0"]] == 5


def test_relation_direction_symmetric_and_duplicate_edge():
    X, A = toy(); assert all((M != M.T).nnz == 0 for M in A.values()); M = sp.coo_matrix((np.ones(2), ([0, 0], [1, 1])), shape=(2, 2)).tocsr(); assert M.data.tolist() == [2.]  # 重复边会合并成权重 2，审计表里会现形


def test_labels_never_enter_features():
    import inspect; assert "y" not in inspect.signature(L.rel_features).parameters
    X, A = toy(); a = L.rel_features(X, A)[0]; y = np.array([1, 0, 1, 0, 1]); y[3:] = 0; assert np.array_equal(a, L.rel_features(X, A)[0], equal_nan=True)


def test_removing_test_labels_keeps_scores():
    import lightgbm as lgb; g = np.random.default_rng(0); X = g.random((300, 4)); y = (X[:, 0] > .5).astype(int); p = np.r_[np.zeros(200), np.full(100, 2)]; f = lambda t: lgb.train({"objective": "binary", "verbose": -1, "deterministic": True, "num_threads": 1, "seed": 0}, lgb.Dataset(X[p == 0], t[p == 0]), 10).predict(X); y2 = y.copy(); y2[p == 2] = 0; assert np.array_equal(f(y), f(y2))


def test_group_split_no_overlap_and_users():
    X, A = toy(); u, exact = L.users(A["rur"]); assert exact and len(set(u[:3])) == 1 and len(set(u)) == 3
    y = np.random.default_rng(0).integers(0, 2, 900); gr = np.repeat(np.arange(300), 3); s = L.split(y, [.6, .2, .2], 1, gr); assert all(len(set(s[gr == i])) == 1 for i in range(300)) and set(s) == {0, 1, 2}


def test_strict_mode_only_receives_from_train():
    X, A = toy(); ok = np.array([True, False, True, True, True]); M = L.restrict(A["rur"], ok); m, d = L.nbr_mean(M, X); assert d.tolist() == [1, 2, 1, 0, 0] and m[0, 0] == 5   # 0 号只收到 2 号
    X2 = X.copy(); X2[1] = 999; assert np.array_equal(L.nbr_mean(M, X2)[0], m)


def test_budget_1000_send_10_by_hand():
    y = np.zeros(1000, int); y[:50] = 1; p = np.zeros(1000); p[:7] = 1.; p[500:503] = .9; b = L.budget(y, p, [.01]); assert b["K@1%"] == 10 and b["命中@1%"] == 7 and b["精确率@1%"] == pytest.approx(.7) and b["召回@1%"] == pytest.approx(7 / 50) and b["每千条误报@1%"] == pytest.approx(300) and b["召回上限@1%"] == pytest.approx(.2)


def test_ties_stable(): assert L.order([.5, .9, .5, .5]).tolist() == [1, 0, 2, 3]


def test_gnn_isolated_and_shape():
    import torch; from c03_gnn import Net, norm
    X, A = toy(); P = {k: norm(v) for k, v in A.items()}; n = Net(1, 4, ("rur", "rsr", "rtr")).eval(); o = n(torch.tensor(X), P); assert o.shape == (5,) and torch.isfinite(o).all()
    z = torch.sparse.mm(P["rur"], torch.tensor(X)); assert z[:3, 0].tolist() == [4, 3, 2] and z[3, 0] == 0
